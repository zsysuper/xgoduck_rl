import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';

function replaceHook(source, needle, replacement) {
  if (source.split(needle).length !== 2) throw new Error(`Liquid Glass hook changed: ${needle}`);
  return source.replace(needle, replacement);
}

// Compile the editor integration without changing the pinned upstream files.
const editorBridge = {
  name: 'editor-glass-bridge',
  setup(plugin) {
    plugin.onLoad({ filter: /[\\/]liquid-glass[\\/]glass-layer\.tsx$/ }, async ({ path }) => {
      const source = await readFile(path, 'utf8');
      const anchor = 'const box = e.target instanceof Element ? e.target : null\n      if (!box) page.scrolled = true';
      // The stationary panel's backdrop excludes its scrolling children.
      const scoped = replaceHook(source, anchor, [
        'const box = e.target instanceof Element ? e.target : null',
        "if (box?.closest('[data-editor-glass=panel][data-glass-skip]') && !box.contains(host)) return",
        'if (!view.visible && box?.contains(host)) { page.stale = true; return }',
        'if (!box) page.scrolled = true',
      ].join('\n      '));
      const contents = listenForBackdrop(invalidateLocalSnapshot(scoped, 'const byScroll = page.scrolled'),
        "host.addEventListener('glass-measure', dirty)", "host.removeEventListener('glass-measure', dirty)", 'host',
        'view.repaint = true; engine.wake()');
      return { contents, loader: 'tsx' };
    });
    plugin.onLoad({ filter: /[\\/]liquid-glass[\\/]glass-popup\.tsx$/ }, async ({ path }) => {
      const source = await readFile(path, 'utf8');
      // The kit's menu is designed over text. Use a clearer material over the
      // editor's 3D scene and keep a light frost on the open option list.
      const clearTrigger = replaceHook(source, 'const TINT = 0.6', 'const TINT = 0.16');
      const clearPopup = replaceHook(clearTrigger, 'const CARD = { tint: 0.6, darkTint: 0.6, dark: [0, 0, 0] as Rgb, blur: 10.25, frostMix: 0.89,',
        'const CARD = { tint: 0.28, darkTint: 0.32, dark: [0, 0, 0] as Rgb, blur: 3.5, frostMix: 0.55,');
      const contents = listenForBackdrop(invalidateLocalSnapshot(clearPopup, 'const carried = rides && page.scrolled'),
        "addEventListener('scroll', onScroll, { passive: true, capture: true })", "removeEventListener('scroll', onScroll, { capture: true })", 'el',
        'if (triggerView) triggerView.repaint = true; if (panelView) panelView.repaint = true; e.wake()');
      return { contents, loader: 'tsx' };
    });
    plugin.onLoad({ filter: /[\\/]liquid-glass[\\/]dom-snapshot\.ts$/ }, async ({ path }) => {
      const source = await readFile(path, 'utf8');
      const anchor = 'export function drawDom(ctx: CanvasRenderingContext2D, root: Element, options: DomSnapshotOptions) {';
      return {
        contents: `import { drawEditorBackdrop } from '../../scene-backdrop';\n` + replaceHook(source, anchor,
          `${anchor}\n  if (drawEditorBackdrop(ctx, root, options, drawDom)) return`),
        loader: 'ts',
      };
    });
  },
};

function invalidateLocalSnapshot(source, anchor) {
  // A shared picture can change without the control or its local canvas moving.
  return "import { EDITOR_BACKDROP_CHANGE, editorBackdropChanged } from '../../scene-backdrop';\n" + replaceHook(source, anchor,
    `if (editorBackdropChanged(page.canvas)) page.stale = true;\n${anchor}`);
}

function listenForBackdrop(source, add, remove, host, requestDraw) {
  // Camera and pose changes change pixels, not the view's geometry or colours.
  const listening = replaceHook(source, add,
    `${add}\nconst onEditorBackdrop = () => { ${requestDraw} };\n${host}.addEventListener(EDITOR_BACKDROP_CHANGE, onEditorBackdrop);`);
  return replaceHook(listening, remove, `${remove}\n${host}.removeEventListener(EDITOR_BACKDROP_CHANGE, onEditorBackdrop);`);
}

await build({
  entryPoints: ['src/editor-glass.tsx'],
  bundle: true,
  minify: true,
  format: 'iife',
  target: 'es2022',
  jsx: 'automatic',
  define: { 'process.env.NODE_ENV': '"production"' },
  legalComments: 'linked',
  outfile: 'editor-glass.js',
  plugins: [editorBridge],
});
