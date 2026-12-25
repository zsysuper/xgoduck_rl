import type { DomSnapshotOptions } from './components/liquid-glass/dom-snapshot';

type PaintDom = (ctx: CanvasRenderingContext2D, root: Element, options: DomSnapshotOptions) => void;
export const EDITOR_BACKDROP_CHANGE = 'editor-backdrop-change';

let revision = 0;
let capturedRevision = -1;
let picture: { context: CanvasRenderingContext2D; box: DOMRect } | undefined;
let capturing = false;
let source: HTMLCanvasElement | null = null;
const paintedRevisions = new WeakMap<HTMLCanvasElement, number>();

export function invalidateEditorBackdrop() { revision++; }

export function editorBackdropChanged(canvas: HTMLCanvasElement) {
  if (paintedRevisions.get(canvas) === revision) return false;
  paintedRevisions.set(canvas, revision);
  return true;
}

// The stage and its 3D canvas are shared by all editor glass layers. Keep a
// viewport-aligned picture around while controls move over the same scene.
export function drawEditorBackdrop(ctx: CanvasRenderingContext2D, root: Element, options: DomSnapshotOptions, paintDom: PaintDom) {
  if (capturing || root !== document.body) return false;
  if (capturedRevision !== revision || !source?.isConnected) {
    if (!source?.isConnected) source = document.querySelector('canvas[data-engine^="three.js"]');
    const stage = source?.closest('[data-camera-controls-version]')?.parentElement?.parentElement;
    if (!stage || !source?.width || !source.height) return false;
    const box = stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(box.width * dpr), height = Math.round(box.height * dpr);
    if (!width || !height) return false;
    const context = picture?.context ?? document.createElement('canvas').getContext('2d');
    if (!context) return false;
    const canvas = context.canvas;
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    context.resetTransform();
    context.clearRect(0, 0, width, height);
    context.setTransform(width / box.width, 0, 0, height / box.height, 0, 0);
    capturing = true;
    try {
      paintDom(context, stage, {
        origin: box, region: box, skip: el => el.hasAttribute('data-glass-skip'),
        onStale: () => { invalidateEditorBackdrop(); options.onStale?.(); },
      });
    } finally {
      capturing = false;
    }
    picture = { context, box };
    capturedRevision = revision;
  }
  if (!picture) return false;
  const { context, box } = picture;
  const { origin, region = box } = options;
  const left = Math.max(box.left, region.left), top = Math.max(box.top, region.top);
  const width = Math.min(box.right, region.right) - left;
  const height = Math.min(box.bottom, region.bottom) - top;
  if (width > 0 && height > 0) {
    const canvas = context.canvas;
    const sx = canvas.width / box.width, sy = canvas.height / box.height;
    ctx.drawImage(canvas, (left - box.left) * sx, (top - box.top) * sy, width * sx, height * sy,
      left - origin.left, top - origin.top, width, height);
  }
  return true;
}
