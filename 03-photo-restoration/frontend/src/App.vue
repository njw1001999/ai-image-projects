<template>
  <div class="page">
    <header>
      <h1>老照片修复与彩色化</h1>
      <p class="sub">
        分阶段流水线：LaMa 修复 → DDColor 上色 → Real-ESRGAN 超分 → GFPGAN 人脸增强 → LAB 后处理
      </p>
      <span v-if="isStub" class="badge warn">stub 模式：未加载真实权重，结果仅用于验证流程</span>
    </header>

    <section class="uploader" v-if="!taskId">
      <input type="file" accept="image/*" @change="onFile" />
      <button :disabled="!file || busy" @click="upload">{{ busy ? '处理中…' : '开始修复' }}</button>
      <p class="hint" v-if="file">已选择 {{ file.name }}</p>
      <p class="error" v-if="error">{{ error }}</p>
    </section>

    <section v-else class="workspace">
      <div class="viewer">
        <!-- 画面层：overlay 画布 / 置信度 / 裂纹叠加都只在这个盒子里，不能盖住下面的工具栏和按钮 -->
        <div class="stage">
          <CompareSlider v-if="after" :before="before" :after="after" />
          <BrushCanvas
            v-else
            ref="brush"
            :src="before"
            :mode="mode"
            :brush-size="brushSize"
            :color="color"
            @hint="onHint"
          />
          <BrushCanvas
            v-if="after && mode !== 'view'"
            ref="brush"
            class="overlay-canvas"
            :src="before"
            :mode="mode"
            :brush-size="brushSize"
            :color="color"
            @hint="onHint"
          />
          <img v-if="showConf && confUrl" class="conf-layer" :src="confUrl" alt="颜色置信度" />
          <img v-if="semanticOn && semantic" class="conf-layer semantic-layer" :src="semantic.overlay" alt="语义校验" />
          <img v-if="showCracks && crackUrl" class="conf-layer crack-layer" :src="crackUrl" alt="疑似裂纹候选" />
        </div>
        <div class="toolbar">
          <div class="tabs">
            <button :class="{ on: mode === 'view' }" @click="mode = 'view'">对比</button>
            <button :class="{ on: mode === 'brush' }" @click="mode = 'brush'">画笔修复</button>
            <button :class="{ on: mode === 'hint' }" @click="mode = 'hint'">点选上色</button>
          </div>
          <template v-if="mode === 'brush'">
            <label>笔刷 <input type="range" min="6" max="80" v-model.number="brushSize" /></label>
            <button @click="applyMask">应用掩码</button>
            <button class="ghost" @click="brush?.clear()">清空</button>
          </template>
          <template v-if="mode === 'hint'">
            <label>颜色 <input type="color" v-model="color" /></label>
            <button @click="applyHints">重新上色</button>
            <button class="ghost" @click="resetHints">清除提示</button>
          </template>
        </div>

        <div class="colorbar" v-if="ready">
          <label class="switch">
            <input type="checkbox" v-model="showConf" /> 色斑热区
          </label>
          <label>抑制强度 <input type="range" min="0" max="1" step="0.05" v-model.number="blotch" /></label>
          <button :disabled="fixing" @click="autoFix">{{ fixing ? '修复中…' : '自动修复色斑' }}</button>
          <button :disabled="checking" @click="checkSemantic">{{ checking ? '检查中…' : '检查语义' }}</button>
          <label class="switch">
            <input type="checkbox" v-model="showCracks" /> 疑似裂纹{{ crackN ? ` (${crackN})` : '' }}
          </label>
          <button :disabled="!crackN || confirming || trimBusy" @click="confirmCracks">
            {{ confirming ? '修复中…' : '确认修复裂纹' }}
          </button>
          <label class="switch" title="预处理阶段把相框/装裱/白点带裁掉（不是当损伤去修），会重算全流程">
            <input type="checkbox" :checked="trimOn" :disabled="trimBusy" @change="toggleTrim($event.target.checked)" /> 自动裁边
          </label>
          <span class="stat" v-if="conf">
            不可信 {{ pct }}% · 平均置信 {{ (conf.conf_mean ?? 0).toFixed(2) }}
          </span>
        </div>
        <p class="note crack-note" v-if="showCracks && crackN">
          <b>橙色线</b> = 几何判据检出的疑似裂纹（跨度 ≥ 短边 30% · 近直线 · 低饱和亮脊 · 两侧梯度对称）。
          自动流程默认「只提示不修」；核对确实是裂纹后点「确认修复裂纹」并入修复掩码重跑，超分按 tile 缓存只重算受影响的块。
        </p>
        <p class="note" v-else-if="showCracks">未检出疑似裂纹：这一层只做提示，不会动衣褶、发丝这类正常线状纹理。</p>
        <p class="note" v-if="showConf && conf">红色热区 = 该处颜色是模型猜的（无纹理证据或色相与本图主色调相反），点选上色可直接改。</p>
        <p class="note" v-if="semanticOn && semantic">
          语义校验（{{ semantic.backend }} / {{ semantic.scene }}）：<b>红框</b> {{ semantic.count }} 处「颜色与场景里该有的材质不符」
          <span v-if="semantic.near_count">，<span class="amber">琥珀框</span> {{ semantic.near_count }} 处「差一点越界」</span>。
          蓝色呢帽这类错误统计上完全正常，只能靠物体先验；红色可直接点选改色，琥珀色先看一眼再决定。
        </p>
      </div>

      <aside class="panel">
        <div class="row">
          <span class="state" :data-state="task?.state">{{ stateText }}</span>
          <span class="progress">{{ Math.round((task?.progress || 0) * 100) }}%</span>
        </div>
        <div class="bar"><i :style="{ width: (task?.progress || 0) * 100 + '%' }"></i></div>

        <ul class="stages">
          <li v-for="s in order" :key="s" :class="{ done: done.has(s) }">
            <span class="name">{{ label[s] }}</span>
            <span class="ms">{{ ms(s) }}</span>
          </li>
        </ul>

        <div class="meta" v-if="task">
          <p>版本 v{{ task.version }} · {{ task.done_stages.length }}/7 阶段</p>
          <p v-if="task.faces?.length">检出人脸 {{ task.faces.length }} 个，融合权重 {{ task.faces[0].w }}</p>
          <p v-if="task.sr_tiles">超分 tile 缓存命中 {{ task.sr_tiles.hits }}/{{ task.sr_tiles.total }} · tile {{ task.sr_tiles.tile_size }}px</p>
          <p v-if="trimText">已自动裁边：{{ trimText }} → 保留 {{ task.trim.rect.join('×') }} 区域</p>
        </div>
        <p class="error" v-if="error">{{ error }}</p>
        <button class="ghost wide" @click="reset">换一张</button>
      </aside>
    </section>
  </div>
</template>

<script setup>
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import CompareSlider from './components/CompareSlider.vue'
import BrushCanvas from './components/BrushCanvas.vue'

const order = ['preprocess', 'inpaint', 'sr', 'colorize', 'composite', 'face', 'post']
const label = {
  preprocess: '预处理 · 裁边/白平衡/掩码',
  inpaint: 'LaMa 缺陷修复',
  sr: 'Real-ESRGAN 超分 L',
  colorize: 'DDColor 低分辨率 ab',
  composite: '引导滤波合成',
  face: 'GFPGAN 人脸残差',
  post: 'LAB 后处理',
}

const file = ref(null)
const taskId = ref('')
const task = ref(null)
const before = ref('')
const after = ref('')
const busy = ref(false)
const error = ref('')
const mode = ref('view')
const color = ref('#c8875a')
const brushSize = ref(24)
const hints = ref([])
const brush = ref(null)
const showConf = ref(false)
const blotch = ref(0.85)
const fixing = ref(false)
// 语义校验是按需的旁路检查：结果只对"当前这张最终图"有效，所以换图/换 hint 都要作废
const semantic = ref(null)
const semanticOn = ref(false)
const checking = ref(false)
// 疑似裂纹：几何判据只做提示层，用户看过橙色候选线后点确认才并入掩码
const showCracks = ref(false)
const confirming = ref(false)
const trimBusy = ref(false)
let timer = null

const done = computed(() => new Set(task.value?.done_stages || []))
const isStub = computed(() => task.value?.adapters?.colorize?.mode === 'stub')
const conf = computed(() => task.value?.confidence || null)
const ready = computed(() => done.value.has('post'))
// 置信度图随 composite 产出；缓存键用产物 key（内容哈希）而不是 version：
// version 在重算开始时就 +1，那一刻新产物还没算完，用 ?v=version 会锁死上一代图。
const confUrl = computed(() => {
  const k = task.value?.outputs?.composite
  return taskId.value && k ? `/api/tasks/${taskId.value}/confidence.png?k=${encodeURIComponent(k)}` : ''
})
const pct = computed(() => Math.round(((conf.value?.low_ratio_after ?? conf.value?.low_ratio) || 0) * 100))
const crackN = computed(() => task.value?.cracks?.n || 0)
// 裂纹候选画在预处理 canonical 上（与 /original.png 同一张图），同样按 preprocess 产物 key 刷缓存
const crackUrl = computed(() => {
  const k = task.value?.outputs?.preprocess
  return taskId.value && k ? `/api/tasks/${taskId.value}/cracks.png?k=${encodeURIComponent(k)}` : ''
})
const trimOn = computed(() => !!task.value?.params?.preprocess?.trim_border)
const trimText = computed(() => {
  const sides = task.value?.trim?.sides
  if (!sides || !Object.keys(sides).length) return ''
  const zh = { top: '上', bottom: '下', left: '左', right: '右' }
  return Object.keys(sides).map((k) => zh[k] || k).join('、') + '边'
})
const stateText = computed(() => ({ queued: '排队中', running: '处理中', done: '已完成', failed: '失败' }[task.value?.state] || '空闲'))
const ms = (s) => {
  const arr = task.value?.timings_ms?.[s]
  return arr ? Math.round(arr[arr.length - 1]) + ' ms' : ''
}

async function api(path, options = {}) {
  const res = await fetch(path, options)
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.status)
  return res.json()
}

function onFile(e) {
  file.value = e.target.files?.[0] || null
}

async function upload() {
  busy.value = true
  error.value = ''
  try {
    const fd = new FormData()
    fd.append('file', file.value)
    const r = await api('/api/tasks', { method: 'POST', body: fd })
    taskId.value = r.task_id
    clearSemantic()
    before.value = `/api/tasks/${r.task_id}/original.png?v=0`
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  } finally {
    busy.value = false
  }
}

async function poll() {
  clearTimeout(timer)
  try {
    const t = await api(`/api/tasks/${taskId.value}`)
    task.value = t
    if (t.outputs?.preprocess) {
      before.value = `/api/tasks/${taskId.value}/original.png?k=${encodeURIComponent(t.outputs.preprocess)}`
    }
    if (t.result_key) {
      after.value = `/api/tasks/${taskId.value}/result.png?k=${encodeURIComponent(t.result_key)}`
    }
    if (t.state === 'done' || t.state === 'failed') return
  } catch (e) {
    error.value = String(e.message || e)
  }
  timer = setTimeout(poll, 900)
}

async function applyHints() {
  error.value = ''
  try {
    await api(`/api/tasks/${taskId.value}/hints`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ points: hints.value, replace: true }),
    })
    clearSemantic()
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  }
}

async function resetHints() {
  hints.value = []
  brush.value?.clear()
  await applyHints()
}

function onHint(p) {
  hints.value = [...hints.value.filter((q) => Math.hypot(q.x - p.x, q.y - p.y) > 12), p]
  if (mode.value === 'hint') applyHints()
}

// 语义报告绑定"某一张最终图"，任何会让出图变化的操作都要把它作废，避免看过期红框
function clearSemantic() {
  semantic.value = null
  semanticOn.value = false
}

// 点选上色/画笔修复时自动打开热区与裂纹图层：用户不该靠肉眼去猜哪里是模型编的
watch(mode, (m) => {
  if (m === 'hint') showConf.value = true
  if (m === 'brush' && crackN.value > 0) showCracks.value = true
})

async function confirmCracks() {
  if (!crackN.value) return
  confirming.value = true
  error.value = ''
  try {
    // ids 传 null = 全部候选；后端把它们画进 user_mask 与已有掩码取并集后重跑
    await api(`/api/tasks/${taskId.value}/cracks/confirm`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ids: null }),
    })
    clearSemantic()
    showCracks.value = false
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  } finally {
    confirming.value = false
  }
}

async function toggleTrim(v) {
  trimBusy.value = true
  error.value = ''
  try {
    await api(`/api/tasks/${taskId.value}/preprocess`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trim_border: v }),
    })
    clearSemantic()
    // canonical 画布尺寸变了：本地 hints 是旧画布像素坐标，清掉避免再点选时把旧坐标
    // 当成新画布坐标发给后端；后端存的 hint 是源图坐标，仍会按新 crop_rect 自动对齐。
    hints.value = []
    brush.value?.clear()
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  } finally {
    trimBusy.value = false
  }
}

async function checkSemantic() {
  checking.value = true
  error.value = ''
  try {
    // 纯读取：跑在最终图上，不动流水线、不重算任何阶段；同图同参数直接读缓存
    const r = await api(`/api/tasks/${taskId.value}/semantic`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ grid: 16, tol: 6, backend: 'template' }),
    })
    semantic.value = r
    semanticOn.value = true
  } catch (e) {
    error.value = String(e.message || e)
  } finally {
    checking.value = false
  }
}

async function autoFix() {
  fixing.value = true
  error.value = ''
  try {
    // 只改 composite 的参数再 advance：上游六阶段命中缓存，秒级返回
    await api(`/api/tasks/${taskId.value}/colorfix`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: blotch.value > 0, strength: blotch.value }),
    })
    clearSemantic()
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  } finally {
    fixing.value = false
  }
}

async function applyMask() {
  error.value = ''
  try {
    const blob = await brush.value?.maskBlob()
    if (!blob) return
    const fd = new FormData()
    fd.append('file', blob, 'mask.png')
    await api(`/api/tasks/${taskId.value}/mask`, { method: 'POST', body: fd })
    brush.value?.clear()
    mode.value = 'view'
    poll()
  } catch (e) {
    error.value = String(e.message || e)
  }
}

function reset() {
  clearTimeout(timer)
  taskId.value = ''
  task.value = null
  after.value = ''
  before.value = ''
  hints.value = []
  mode.value = 'view'
  file.value = null
  showCracks.value = false
  clearSemantic()
}

onBeforeUnmount(() => clearTimeout(timer))
</script>

<style scoped>
.page {
  max-width: 1180px;
  margin: 0 auto;
  padding: 28px 20px 60px;
}
h1 {
  font-size: 24px;
  margin: 0 0 6px;
}
.sub {
  color: #6b7280;
  font-size: 13px;
  margin: 0 0 10px;
}
.badge {
  display: inline-block;
  font-size: 12px;
  padding: 3px 10px;
  border-radius: 999px;
}
.badge.warn {
  background: #fff4e5;
  color: #9a5b00;
}
.uploader {
  margin-top: 40px;
  padding: 28px;
  border: 1px dashed #d1d5db;
  border-radius: 14px;
  text-align: center;
}
button {
  border: 1px solid #d1d5db;
  background: #fff;
  color: #111827;
  padding: 8px 14px;
  border-radius: 9px;
  font-size: 13px;
  cursor: pointer;
}
button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
button.ghost {
  border-color: transparent;
  background: #f3f4f6;
}
button.wide {
  width: 100%;
  margin-top: 12px;
}
.workspace {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 20px;
  margin-top: 20px;
}
.viewer {
  position: relative;
}
.stage {
  position: relative;
}
.semantic-layer {
  z-index: 3;
}
.crack-layer {
  z-index: 4;
}
.crack-note {
  color: #7c2d12;
  background: #fff7ed;
}
.conf-layer {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: auto;
  pointer-events: none;
  border-radius: 12px;
}
.colorbar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 10px;
  padding: 8px 12px;
  background: #fafaf9;
  border: 1px solid #eee;
  border-radius: 10px;
  font-size: 12px;
  color: #4b5563;
}
.colorbar .switch {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-weight: 600;
  color: #111827;
}
.colorbar .stat {
  margin-left: auto;
  color: #6b7280;
}
.note .amber {
  color: #b45309;
  font-weight: 600;
}
.note {
  font-size: 12px;
  color: #92400e;
  background: #fffbeb;
  border-radius: 8px;
  padding: 6px 10px;
  margin: 8px 0 0;
}
.overlay-canvas {
  position: absolute;
  inset: 0;
}
.toolbar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 12px;
}
.tabs {
  display: flex;
  background: #f3f4f6;
  padding: 3px;
  border-radius: 10px;
}
.tabs button {
  border: none;
  background: transparent;
  padding: 6px 12px;
}
.tabs button.on {
  background: #fff;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
}
label {
  font-size: 12px;
  color: #4b5563;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
input[type='range'] {
  width: 110px;
}
.panel {
  background: #fff;
  border: 1px solid #e5e7eb;
  border-radius: 14px;
  padding: 16px;
  height: fit-content;
}
.row {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
  margin-bottom: 8px;
}
.state {
  font-weight: 600;
}
.state[data-state='failed'] {
  color: #b91c1c;
}
.state[data-state='done'] {
  color: #047857;
}
.bar {
  height: 6px;
  background: #f3f4f6;
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 14px;
}
.bar i {
  display: block;
  height: 100%;
  background: #111827;
  transition: width 0.3s;
}
.stages {
  list-style: none;
  padding: 0;
  margin: 0;
  font-size: 12px;
}
.stages li {
  display: flex;
  justify-content: space-between;
  padding: 7px 0;
  color: #9ca3af;
  border-bottom: 1px dashed #f1f5f9;
}
.stages li.done {
  color: #111827;
}
.stages .ms {
  color: #6b7280;
}
.meta {
  font-size: 12px;
  color: #6b7280;
  margin-top: 12px;
}
.hint {
  color: #6b7280;
  font-size: 12px;
}
.error {
  color: #b91c1c;
  font-size: 12px;
}
@media (max-width: 860px) {
  .workspace {
    grid-template-columns: 1fr;
  }
}
</style>