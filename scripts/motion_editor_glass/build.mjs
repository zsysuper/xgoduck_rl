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
      return { contents: invalidateLocalSnapshot(scoped, 'const byScroll = page.scrolled'), loader: 'tsx' };
    });
    plugin.onLoad({ filter: /[\\/]liquid-glass[\\/]glass-popup\.tsx$/ }, async ({ path }) => {
      const source = await readFile(path, 'utf8');
      return { contents: invalidateLocalSnapshot(source, 'const carried = rides && page.scrolled'), loader: 'tsx' };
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
    plugin.onLoad({ filter: /[\\/]liquid-glass[\\/]engine\.ts$/ }, async ({ path }) => {
      const source = await readFile(path, 'utf8');
      const anchor = 'const dpr = Math.min(window.devicePixelRatio || 1, 2)';
      // Text is native DOM; only the large untextured glass surfaces use a
      // smaller raster. Buttons, menus and the tab lens keep the original DPR.
      return { contents: replaceHook(source, anchor,
        "const dpr = Math.min(window.devicePixelRatio || 1, m.height > 160 && v.canvas.parentElement?.matches('[data-editor-glass=panel], [data-editor-glass=group]') ? 1.25 : 2)"), loader: 'ts' };
    });
  },
};

function invalidateLocalSnapshot(source, anchor) {
  // A shared picture can change without the control or its local canvas moving.
  return "import { editorBackdropChanged } from '../../scene-backdrop';\n" + replaceHook(source, anchor,
    `if (editorBackdropChanged(page.canvas)) page.stale = true;\n${anchor}`);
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
