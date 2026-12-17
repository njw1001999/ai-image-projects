<template>
  <div class="wrap">
    <img :src="src" @load="onLoad" alt="" draggable="false" />
    <canvas
      ref="view"
      class="overlay"
      :style="{ pointerEvents: mode === 'view' ? 'none' : 'auto' }"
      @pointerdown="onDown"
      @pointermove="onMove"
      @pointerup="onUp"
      @pointercancel="onUp"
    ></canvas>
  </div>
</template>

<script setup>
import { ref, watch } from 'vue'

const props = defineProps({
  src: String,
  mode: { type: String, default: 'view' }, // view | brush | hint
  brushSize: { type: Number, default: 24 },
  color: { type: String, default: '#c8875a' },
})
const emit = defineEmits(['hint', 'mask'])

const view = ref(null)
let mask = null
let drawing = false
let last = null

function onLoad(e) {
  const img = e.target
  view.value.width = img.naturalWidth
  view.value.height = img.naturalHeight
  mask = document.createElement('canvas')
  mask.width = img.naturalWidth
  mask.height = img.naturalHeight
  const ctx = mask.getContext('2d')
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, mask.width, mask.height)
  emit('mask', mask)
}

function toCanvasPt(e) {
  const r = view.value.getBoundingClientRect()
  return {
    x: ((e.clientX - r.left) / r.width) * view.value.width,
    y: ((e.clientY - r.top) / r.height) * view.value.height,
  }
}

function paint(ctx, color, alpha, size, from, to) {
  ctx.strokeStyle = color
  ctx.fillStyle = color
  ctx.globalAlpha = alpha
  ctx.lineWidth = size
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  ctx.beginPath()
  if (from) ctx.moveTo(from.x, from.y)
  ctx.lineTo(to.x, to.y)
  ctx.stroke()
  ctx.globalAlpha = 1
}

function onDown(e) {
  if (props.mode === 'view' || !mask) return
  const p = toCanvasPt(e)
  if (props.mode === 'hint') {
    const v = view.value.getContext('2d')
    v.globalAlpha = 0.9
    v.fillStyle = props.color
    v.beginPath()
    v.arc(p.x, p.y, 7, 0, Math.PI * 2)
    v.fill()
    v.globalAlpha = 1
    emit('hint', { x: Math.round(p.x), y: Math.round(p.y), color: props.color })
    return
  }
  drawing = true
  last = p
  view.value.setPointerCapture(e.pointerId)
  paint(mask.getContext('2d'), '#fff', 1, props.brushSize, null, p)
  paint(view.value.getContext('2d'), '#ff3b30', 0.5, props.brushSize, null, p)
}

function onMove(e) {
  if (!drawing) return
  const p = toCanvasPt(e)
  paint(mask.getContext('2d'), '#fff', 1, props.brushSize, last, p)
  paint(view.value.getContext('2d'), '#ff3b30', 0.5, props.brushSize, last, p)
  last = p
}

function onUp() {
  drawing = false
  last = null
}

function clear() {
  const v = view.value.getContext('2d')
  v.clearRect(0, 0, view.value.width, view.value.height)
  if (mask) {
    const m = mask.getContext('2d')
    m.fillStyle = '#000'
    m.fillRect(0, 0, mask.width, mask.height)
  }
}

function maskBlob() {
  return new Promise((resolve) => (mask ? mask.toBlob(resolve, 'image/png') : resolve(null)))
}

watch(() => props.mode, clear)
defineExpose({ clear, maskBlob })
</script>

<style scoped>
.wrap {
  position: relative;
  line-height: 0;
  border-radius: 12px;
  overflow: hidden;
  touch-action: none;
}
.wrap img {
  width: 100%;
  display: block;
}
.overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
}
</style>