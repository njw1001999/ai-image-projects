<template>
  <div ref="box" class="cmp">
    <img class="base" :src="before" alt="原图" draggable="false" />
    <div class="after" :style="{ clipPath: `inset(0 0 0 ${pos}%)` }">
      <img :src="after" alt="修复结果" draggable="false" />
    </div>
    <div class="handle" :style="{ left: pos + '%' }" @pointerdown="start" />
    <span class="tag left">原图</span>
    <span class="tag right">修复后</span>
  </div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue'

defineProps({ before: String, after: String })
const box = ref(null)
const pos = ref(50)
let dragging = false

function start(e) {
  dragging = true
  e.currentTarget.setPointerCapture(e.pointerId)
}
function move(e) {
  if (!dragging || !box.value) return
  const r = box.value.getBoundingClientRect()
  pos.value = Math.min(100, Math.max(0, ((e.clientX - r.left) / r.width) * 100))
}
function end() {
  dragging = false
}
onMounted(() => {
  window.addEventListener('pointermove', move)
  window.addEventListener('pointerup', end)
})
onBeforeUnmount(() => {
  window.removeEventListener('pointermove', move)
  window.removeEventListener('pointerup', end)
})
</script>

<style scoped>
.cmp {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: 12px;
  background: #111;
  user-select: none;
  touch-action: none;
  line-height: 0;
}
.base {
  width: 100%;
  display: block;
}
.after {
  position: absolute;
  inset: 0;
  will-change: clip-path;
}
.after img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.handle {
  position: absolute;
  top: 0;
  bottom: 0;
  width: 2px;
  background: #fff;
  box-shadow: 0 0 6px rgba(0, 0, 0, 0.5);
  cursor: ew-resize;
}
.handle::after {
  content: '';
  position: absolute;
  top: 50%;
  left: 50%;
  width: 30px;
  height: 30px;
  border-radius: 50%;
  background: #fff;
  transform: translate(-50%, -50%);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
}
.tag {
  position: absolute;
  top: 10px;
  padding: 3px 10px;
  font-size: 12px;
  line-height: 1.4;
  color: #fff;
  background: rgba(0, 0, 0, 0.55);
  border-radius: 999px;
}
.tag.left {
  left: 10px;
}
.tag.right {
  right: 10px;
}
</style>