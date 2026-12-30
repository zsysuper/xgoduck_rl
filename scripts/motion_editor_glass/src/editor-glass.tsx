/* Native Viser controls keep their DOM, state and events. Only their surface is glass. */
import { memo, useEffect, useLayoutEffect, useMemo, useRef } from 'react';
import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { GlassLayer, type GlassOptics } from './components/liquid-glass/glass-layer';
import { GlassPopupAnchor, GlassPopupSurface, useGlassPopup } from './components/liquid-glass/glass-popup';
import { GlassTabBar } from './components/liquid-glass/glass-tab-bar';
import { MIRROR, QUICK } from './components/liquid-glass/engine';
import { EDITOR_BACKDROP_CHANGE, invalidateEditorBackdrop } from './scene-backdrop';

// Configure the exported timing table without changing the vendored engine.
QUICK.stretch.open = 3.8;
QUICK.stretch.close = 3.0;
// Live scene reflections already follow each frame. Comparing their pictures
// for a second fade forces synchronous GPU readback on every visible surface.
MIRROR.fade = 0;

type Kind = 'panel' | 'group' | 'button' | 'thumb' | 'tabs' | 'select' | 'menu' | 'checkbox' | 'switch' | 'input';
type Surface = { host: HTMLElement; kind: Kind; id: number; selected: boolean; disabled: boolean; value?: string; popup?: HTMLElement; open?: boolean };
const PANEL = '[data-testid="floating-panel"]:has(#motion-editor-style)';

function trackPanelPosition(panel: HTMLElement) {
  // Viser uses a compositor translation while the pointer is held, then
  // commits the same position to left/top on release.
  const position = () => `${panel.style.left}/${panel.style.right}/${panel.style.top}/${panel.style.bottom}/${panel.style.transform}`;
  let previous = position();
  const observer = new MutationObserver(() => {
    const next = position();
    if (next === previous) return;
    previous = next;
    // Moving this container shifts its glass over a stationary scene, just as
    // scrolling it does. The kit's capture listeners refresh layers, popup
    // anchors and the tab lens together on the next draw.
    panel.dispatchEvent(new Event('scroll'));
  });
  observer.observe(panel, { attributes: true, attributeFilter: ['style'] });
  return () => observer.disconnect();
}

const SELECTORS: [Kind, string][] = [
  ['panel', PANEL],
  // On small screens Viser uses a docked Paper instead of a floating panel.
  ['panel', '.mantine-Paper-root:has(#motion-editor-style):not([data-with-border])'],
  ['group', '.mantine-Paper-root[data-with-border]:not(:has(#editor-controls-column, #editor-angles-column))'],
  ['button', '.mantine-Button-root, .mantine-ActionIcon-root, .mantine-NumberInput-control'],
  ['thumb', '.mantine-Slider-thumb, .mantine-ColorInput-thumb'],
  ['tabs', '.mantine-Tabs-list'],
  ['checkbox', '.mantine-Checkbox-inner'],
  ['switch', '.mantine-Switch-thumb'],
  ['input', '.mantine-TextInput-wrapper, .mantine-NumberInput-wrapper, .mantine-Textarea-wrapper'],
  ['select', '.mantine-Select-wrapper, .mantine-ColorInput-wrapper'],
  ['menu', '.mantine-ColorInput-dropdown'],
];
const LIGHT: GlassOptics = {
  tintColor: '#eaf4ff', saturation: 1.35, clearBlur: 0, clearBlurEdge: 0.4,
  refraction: 0.4, dispersion: 0.025, rim: 0.5, rimWidth: 0.45, bevel: 0.3,
  reflection: 0.2, inner: 0.5, fresnel: 0.5, caustic: 0.4,
  shadow: 0.3, borderColor: '#ffffff', borderAlpha: 0.22,
};
const DARK: GlassOptics = { ...LIGHT, tintColor: '#294e78', borderColor: '#b8dcff', borderAlpha: 0.26 };
const SELECTED_LIGHT: GlassOptics = { ...LIGHT, tintColor: '#3278ef', borderAlpha: 0.4 };
const SELECTED_DARK: GlassOptics = { ...DARK, tintColor: '#4589eb', borderAlpha: 0.4 };
const THUMB: GlassOptics = { ...LIGHT, tintColor: '#ffffff', shadow: 0.3 };
// Only the outer panel uses a narrow bezel. Groups retain the kit's wider
// liquid edge, which makes the scene bend as it crosses a group boundary.
const PANEL_LIGHT: GlassOptics = { ...LIGHT, bendMode: 'bezel', bendDepth: 0.06,
  refraction: 0.6, dispersion: 0.01, zoom: 1, mirror: 0, reflection: 0.12, rimShine: 0.22,
  shadow: 0, pointerLight: false, cursorLight: false };
const PANEL_DARK: GlassOptics = { ...PANEL_LIGHT, tintColor: DARK.tintColor, borderColor: DARK.borderColor };
const INK: GlassOptics = { ...DARK, tintColor: '#242c31', borderColor: '#d0dce3', saturation: 0.65 };
const PANEL_INK: GlassOptics = { ...PANEL_DARK, tintColor: INK.tintColor, borderColor: INK.borderColor, saturation: INK.saturation };
const SELECTED_INK: GlassOptics = { ...INK, tintColor: '#607884', borderAlpha: 0.3 };
const ORANGE: GlassOptics = { ...LIGHT, tintColor: '#ffe3c0', borderColor: '#fff6e5', saturation: 1.1 };
const PINK: GlassOptics = { ...LIGHT, tintColor: '#ffe1ee', borderColor: '#fff1f9', saturation: 1.1 };
const PANEL_ORANGE: GlassOptics = { ...PANEL_LIGHT, tintColor: ORANGE.tintColor, borderColor: ORANGE.borderColor };
const PANEL_PINK: GlassOptics = { ...PANEL_LIGHT, tintColor: PINK.tintColor, borderColor: PINK.borderColor };
const SELECTED_ORANGE: GlassOptics = { ...ORANGE, tintColor: '#e99b52', borderAlpha: 0.3 };
const SELECTED_PINK: GlassOptics = { ...PINK, tintColor: '#e296b8', borderAlpha: 0.3 };

// Scene changes refresh only the visible layers' backdrop pixels.
// Scroll and control animations still use the component's own invalidation.
const sceneLayers = new Set<HTMLElement>();
const visibleLayers = new Set<HTMLElement>();
const sceneVisibility = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const host = entry.target as HTMLElement;
    if (entry.isIntersecting && sceneLayers.has(host)) visibleLayers.add(host);
    else visibleLayers.delete(host);
  }
});

function observeBackdrop(host: HTMLElement) {
  sceneLayers.add(host);
  sceneVisibility.observe(host);
  return () => {
    sceneLayers.delete(host);
    visibleLayers.delete(host);
    sceneVisibility.unobserve(host);
  };
}

const NativeSelect = memo(function NativeSelect({ surface }: { surface: Surface }) {
  const { host, popup: menu, open = false } = surface;
  const popup = useGlassPopup({ surface: 'liquid', tempo: 'quick' });
  const wasOpen = useRef(false);
  const currentOpen = useRef(open);
  currentOpen.current = open;
  useLayoutEffect(() => {
    host.dataset.glassHost = '';
    host.dataset.glassAnchor = '';
    host.dataset.editorGlass = 'select';
    const stopBackdrop = observeBackdrop(host);
    const canvas = Array.from(host.children).find((child) => child instanceof HTMLCanvasElement);
    if (canvas) host.prepend(canvas);
    return () => {
      stopBackdrop();
      delete host.dataset.glassHost;
      delete host.dataset.glassAnchor;
      delete host.dataset.editorGlass;
    };
  }, [host]);
  useLayoutEffect(() => {
    if (!menu) return;
    menu.dataset.glassPopup = '';
    menu.dataset.glassSkip = '';
    menu.dataset.editorGlass = 'menu';
    const canvas = Array.from(menu.children).find((child) => child instanceof HTMLCanvasElement);
    if (canvas) menu.prepend(canvas);
    return () => {
      for (const name of ['glassPopup', 'glassSkip', 'editorGlass', 'editorClosed', 'open', 'endingStyle']) delete menu.dataset[name];
      wasOpen.current = false;
    };
  }, [menu]);
  useLayoutEffect(() => {
    if (!menu) return;
    if (open) {
      delete menu.dataset.editorClosed;
      menu.dataset.open = '';
      delete menu.dataset.endingStyle;
      menu.querySelectorAll<HTMLElement>('[role="option"]').forEach((item, index) => {
        item.style.setProperty('--glass-i', String(index));
      });
    } else {
      delete menu.dataset.open;
      if (wasOpen.current && !menu.hasAttribute('data-editor-closed') && !menu.hasAttribute('data-ending-style')
          && !matchMedia('(prefers-reduced-motion: reduce)').matches
          && !menu.hasAttribute('data-glass-off')) menu.dataset.endingStyle = '';
    }
    wasOpen.current = open;
  }, [menu, open]);
  useEffect(() => {
    if (!menu || open || !menu.hasAttribute('data-ending-style')) return;
    const finish = () => {
      if (currentOpen.current) return;
      // Keep the last box measurable for the anchor's final frame. Hiding the
      // native dropdown with display:none would move its reference to (0, 0).
      menu.dataset.editorClosed = '';
      delete menu.dataset.endingStyle;
    };
    // Mantine keeps its hidden dropdown mounted. Hold only its visual surface
    // until the upstream engine finishes the return to the control.
    let frame = 0;
    let watched: Animation | undefined;
    const watch = () => {
      if (currentOpen.current || !menu.hasAttribute('data-ending-style')) return;
      const animation = menu.querySelector('[data-glass-hold]')?.getAnimations()[0];
      if (!animation || animation.playState === 'finished') { finish(); return; }
      // A native visibility update may replace the CSS hold animation. Follow
      // the current one rather than leaving the rejected finished promise behind.
      if (watched !== animation) {
        watched = animation;
        animation.finished.then(finish, () => { watched = undefined; });
      }
      frame = requestAnimationFrame(watch);
    };
    frame = requestAnimationFrame(watch);
    const timeout = setTimeout(finish, 1200);
    return () => { cancelAnimationFrame(frame); clearTimeout(timeout); };
  }, [menu, open]);
  return <>
    {createPortal(<GlassPopupAnchor popup={popup} />, host)}
    {menu ? createPortal(<GlassPopupSurface popup={popup} />, menu) : null}
  </>;
});

const NativeTabs = memo(function NativeTabs({ surface }: { surface: Surface }) {
  const { host, value } = surface;
  const options = useMemo(() => Array.from(host.querySelectorAll<HTMLButtonElement>(':scope > [role="tab"]')), [host]);
  const items = useMemo(() => options.map((tab, index) => ({
    value: tab.id, label: tab.textContent?.trim() ?? '', disabled: tab.disabled,
    icon: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
      {index === 0 ? <><rect x="4" y="4" width="16" height="16" rx="4" /><path d="m10 8 6 4-6 4Z" /></>
        : index === 1 ? <><path d="M3 7a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z" /></>
        : <><path d="M5 4v16M12 4v16M19 4v16" /><path d="M3 9h4M10 15h4M17 8h4" /></>}
    </svg>,
  })), [options]);
  useLayoutEffect(() => {
    host.dataset.editorGlass = 'tabs';
    host.removeAttribute('role');
    host.removeAttribute('aria-orientation');
    return () => {
      delete host.dataset.editorGlass;
      host.setAttribute('role', 'tablist');
      host.setAttribute('aria-orientation', 'horizontal');
    };
  }, [host]);
  useEffect(() => {
    const linkPanels = () => {
      host.querySelectorAll<HTMLElement>('.editor-tabbar [role="tab"]').forEach((tab, index) => {
        const panelId = options[index]?.getAttribute('aria-controls');
        if (!panelId) return;
        tab.setAttribute('aria-controls', panelId);
        document.getElementById(panelId)?.setAttribute('aria-labelledby', tab.id);
      });
    };
    const frame = requestAnimationFrame(linkPanels);
    return () => cancelAnimationFrame(frame);
  }, [host, options, value]);
  return createPortal(<GlassTabBar aria-label="动作编辑器页面" className="editor-tabbar" style={{ width: '100%' }}
    items={items} value={value} onValueChange={next => options.find(tab => tab.id === next)?.click()}
    surface="liquid" lens="liquid" tint={0.18} optics={LIGHT} live />, host);
});

const NativeGlass = memo(function NativeGlass({ surface, dark, palette, customColor }: { surface: Surface; dark: boolean; palette: string; customColor: string }) {
  const { host, kind, selected, disabled } = surface;
  useLayoutEffect(() => {
    host.dataset.glassHost = '';
    host.dataset.editorGlass = kind;
    const stopBackdrop = observeBackdrop(host);
    // Sample the scene behind the editor, not other live glass canvases in
    // its scrolling content. The upstream snapshotter skips this subtree.
    if (kind === 'panel') host.dataset.glassSkip = '';
    const stopTracking = kind === 'panel' && host.matches(PANEL) ? trackPanelPosition(host) : undefined;
    // A portal normally appends. The library requires the canvas as the FIRST child.
    const canvas = Array.from(host.children).find((child) => child instanceof HTMLCanvasElement);
    if (canvas) host.prepend(canvas);
    return () => {
      stopTracking?.();
      delete host.dataset.glassHost;
      delete host.dataset.editorGlass;
      stopBackdrop();
      if (kind === 'panel') delete host.dataset.glassSkip;
    };
  }, [host, kind]);
  const ink = palette === '暗色';
  const orange = palette === '橙色';
  const pink = palette === '粉色';
  const useBezel = kind === 'panel' || kind === 'menu';
  const customOptics = useMemo<GlassOptics>(() => ({ ...(useBezel ? PANEL_LIGHT : LIGHT),
    tintColor: customColor, borderColor: dark ? '#cbdce8' : '#ffffff' }), [useBezel, customColor, dark]);
  const optics = palette === '自定义' && kind !== 'thumb' ? customOptics : useBezel
    ? (orange ? PANEL_ORANGE : pink ? PANEL_PINK : ink ? PANEL_INK : dark ? PANEL_DARK : PANEL_LIGHT)
    : kind === 'thumb' ? THUMB : selected
      ? (orange ? SELECTED_ORANGE : pink ? SELECTED_PINK : ink ? SELECTED_INK : dark ? SELECTED_DARK : SELECTED_LIGHT)
      : (orange ? ORANGE : pink ? PINK : ink ? INK : dark ? DARK : LIGHT);
  const surfaceOptics = useMemo<GlassOptics>(() => kind === 'menu' || kind === 'select'
    ? { ...optics, bendMode: 'bezel', bendDepth: 0.02, refraction: 0.16, dispersion: 0.005,
      rim: 0.25, rimWidth: 0.3, rimShine: 0.08, reflection: 0.05,
      shadow: 0.12, shadowSoftness: 0.35, shadowOffset: 0.35, inner: 0.3, fresnel: 0.25 }
    : kind === 'group' ? { ...optics, shadow: 0 } : optics, [optics, kind]);
  return createPortal(
    <GlassLayer surface="liquid" material="clear" blur={kind === 'menu' ? 8 : kind === 'select' ? 2 : 0}
      tint={kind === 'thumb' ? 0.8 : selected ? 0.5 : kind === 'panel' ? 0.045 : kind === 'group' ? 0.09 : kind === 'menu' ? 0.74 : kind === 'select' ? 0.32 : 0.13}
      optics={surfaceOptics} live={false} swell={kind === 'button' || kind === 'thumb' || kind === 'checkbox'} pull={kind === 'button'} disabled={disabled}
      flash={kind === 'input' || kind === 'switch' ? 0.35 : 0}
      pulse={kind === 'checkbox' || kind === 'switch' ? Number(selected) : undefined}
      trigger={kind === 'thumb' ? '.mantine-Slider-root, .mantine-ColorInput-saturation, .mantine-ColorInput-slider' : kind === 'checkbox' ? '.mantine-Checkbox-root' : kind === 'switch' ? '.mantine-Switch-root' : undefined}
      except={kind === 'panel' ? '[data-testid="floating-panel"], [data-editor-glass="panel"], [data-editor-glass="menu"]' : undefined}
    />, host,
  );
});

const SyncTheme = memo(function SyncTheme({ host, dark, palette, customColor }: { host: HTMLElement; dark: boolean; palette: string; customColor: string }) {
  useEffect(() => {
    // Notify the upstream engine after React commits the new optics. It
    // observes data-theme, not Viser's attributes, to reread every canvas.
    const theme = `${palette}/${dark ? 'dark' : 'light'}/${customColor}`;
    invalidateEditorBackdrop();
    if (host.dataset.theme !== theme) host.dataset.theme = theme;
  }, [host, dark, palette, customColor]);
  return null;
});

function start() {
  // This root owns only portals; it never reconciles Viser's children.
  const mount = document.createElement('div');
  mount.hidden = true;
  mount.dataset.glassSkip = '';
  document.body.append(mount);
  const root = createRoot(mount);
  let sceneFrame = 0;
  let sceneRevision = -1;
  let sceneTail = 0;
  const backdropChange = new Event(EDITOR_BACKDROP_CHANGE);
  const refreshScene = () => {
    const preferences = (window as typeof window & {
      XgoDuckPreferences?: { readSceneRevision?: () => number };
    }).XgoDuckPreferences;
    const revision = preferences?.readSceneRevision?.();
    if (revision !== undefined && revision !== sceneRevision) {
      sceneRevision = revision;
      // Keep one follow-up frame for a renderer scheduled after this callback.
      sceneTail = 2;
    }
    if (sceneTail > 0) {
      sceneTail--;
      invalidateEditorBackdrop();
      for (const host of visibleLayers) host.dispatchEvent(backdropChange);
    }
    sceneFrame = requestAnimationFrame(refreshScene);
  };
  sceneFrame = requestAnimationFrame(refreshScene);
  addEventListener('resize', invalidateEditorBackdrop);
  const ids = new WeakMap<HTMLElement, number>();
  let nextId = 0;
  let previous: Surface[] = [];
  let previousDark: boolean | undefined;
  let previousPalette: string | undefined;
  let previousColor: string | undefined;
  let scheduled = false;
  const menuOwners = new WeakMap<HTMLElement, HTMLElement>();
  const selectMenus = new WeakMap<HTMLElement, HTMLElement>();
  let lastSelect: HTMLElement | null = null;

  function syncMenus() {
    if (!document.querySelector('#motion-editor-style')) return;
    const focusedSelect = document.activeElement?.closest<HTMLElement>('.mantine-Select-wrapper');
    for (const menu of document.querySelectorAll<HTMLElement>('.mantine-Select-dropdown')) {
      // Read Mantine's state, not the display override used during our exit.
      if (menu.style.display === 'none') {
        // Update the contract in this mutation microtask, before the engine can
        // read a hidden box while it still believes that the menu is open.
        if (menu.hasAttribute('data-open')) {
          delete menu.dataset.open;
          if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !menu.hasAttribute('data-glass-off')) menu.dataset.endingStyle = '';
          else menu.dataset.editorClosed = '';
        }
        continue;
      }
      if (!menu.offsetHeight) continue;
      const owner = menuOwners.get(menu) ?? focusedSelect ?? lastSelect;
      if (owner?.closest(PANEL) || owner?.closest('.mantine-Paper-root:has(#motion-editor-style)')) {
        menuOwners.set(menu, owner);
        selectMenus.set(owner, menu);
        // Remove the native popup face BEFORE the next paint, while React
        // mounts the shared glass. Otherwise a full rectangle flashes first.
        menu.dataset.glassPopup = '';
        menu.dataset.glassSkip = '';
        menu.dataset.editorGlass = 'menu';
        delete menu.dataset.editorClosed;
        delete menu.dataset.endingStyle;
        menu.dataset.open = '';
        const rect = menu.getBoundingClientRect();
        for (const [name, value] of [['left', rect.left], ['top', rect.top], ['width', rect.width]] as const) {
          const key = `--editor-popup-${name}`;
          const position = `${value}px`;
          if (menu.style.getPropertyValue(key) !== position) menu.style.setProperty(key, position);
        }
      }
    }
  }

  function sync() {
    scheduled = false;
    const marker = document.querySelector('#motion-editor-style');
    const dark = document.documentElement.dataset.mantineColorScheme === 'dark';
    const palette = document.documentElement.dataset.editorAppearance ?? '深色';
    const customColor = document.documentElement.dataset.editorCustomColor ?? '#8fb1d4';
    const surfaces: Surface[] = [];
    const seen = new Set<HTMLElement>();
    syncMenus();
    if (marker) for (const [kind, selector] of SELECTORS) {
      for (const host of document.querySelectorAll<HTMLElement>(selector)) {
        if (seen.has(host)) continue;
        // A Paper wrapping the floating panel is not a second glass panel.
        if (kind === 'panel' && !host.matches(PANEL) && host.closest(PANEL)) continue;
        if (kind === 'menu') {
          if (host.matches('.mantine-Select-dropdown') && menuOwners.has(host)) continue;
          // Mantine portals its menus into body. Only attach the visible menu
          // opened from an editor input; keep it while focus is inside it.
          if (!host.offsetWidth || !host.offsetHeight) continue;
          const focused = document.activeElement;
          if (!focused?.closest(PANEL) && !focused?.closest('.mantine-Paper-root:has(#motion-editor-style)') && !host.contains(focused)
              && !previous.some((surface) => surface.host === host)) continue;
        } else if (kind !== 'panel' && !host.closest(PANEL) && !host.closest('.mantine-Paper-root:has(#motion-editor-style)')
            && !(kind === 'thumb' && host.closest('.mantine-ColorInput-dropdown[data-editor-glass="menu"]'))) continue;
        seen.add(host);
        if (!ids.has(host)) ids.set(host, ++nextId);
        const menu = kind === 'select' ? selectMenus.get(host) : undefined;
        const input = kind === 'switch' ? host.closest('.mantine-Switch-root')?.querySelector('input') : host.querySelector('input');
        surfaces.push({ host, kind, id: ids.get(host)!, popup: menu?.isConnected ? menu : undefined,
          open: menu?.isConnected && menu.style.display !== 'none',
          value: kind === 'tabs' ? host.querySelector(':scope > [role="tab"][aria-selected="true"]')?.id : undefined,
          selected: (kind === 'checkbox' || kind === 'switch') ? !!input?.checked
            : host.getAttribute('aria-pressed') === 'true' || host.textContent?.trim() === '播放',
          disabled: host.matches(':disabled') || host.getAttribute('aria-disabled') === 'true'
            || !!input?.disabled });
      }
    }
    // Status text changes on playback; unchanged surfaces must not re-render.
    if (dark === previousDark && palette === previousPalette && customColor === previousColor && surfaces.length === previous.length && surfaces.every((surface, index) => {
      const old = previous[index];
      return old.host === surface.host && old.kind === surface.kind && old.selected === surface.selected && old.disabled === surface.disabled
        && old.popup === surface.popup && old.open === surface.open && old.value === surface.value;
    })) return;
    previous = surfaces;
    previousDark = dark;
    previousPalette = palette;
    previousColor = customColor;
    root.render(<>{surfaces.map((surface) => surface.kind === 'select' && surface.host.matches('.mantine-Select-wrapper')
      ? <NativeSelect key={surface.id} surface={surface} />
      : surface.kind === 'tabs' ? <NativeTabs key={surface.id} surface={surface} />
      : <NativeGlass key={surface.id} surface={surface} dark={dark} palette={palette} customColor={customColor} />)}
      <SyncTheme host={mount} dark={dark} palette={palette} customColor={customColor} />
    </>);
  }
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(sync);
  }
  const observer = new MutationObserver((records) => {
    // The popup engine writes its reveal progress each frame. Those writes
    // do not change native state and must not scan/re-render the whole editor.
    const ownStyle = /--(?:glass-[^:;]+|editor-popup-[^:;]+)\s*:[^;]*;?\s*/g;
    const changed = records.some((record) => record.attributeName !== 'style'
      || (record.target instanceof HTMLElement && record.target.matches('.mantine-Popover-dropdown')
        && (record.oldValue ?? '').replace(ownStyle, '') !== (record.target.getAttribute('style') ?? '').replace(ownStyle, '')));
    if (changed) { syncMenus(); schedule(); }
  });
  observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeOldValue: true,
    attributeFilter: ['disabled', 'aria-disabled', 'aria-pressed', 'aria-selected', 'data-expanded', 'style'] });
  document.addEventListener('focusin', schedule);
  document.addEventListener('change', schedule);
  const trackSelect = (event: PointerEvent) => {
    lastSelect = event.target instanceof Element ? event.target.closest<HTMLElement>('.mantine-Select-wrapper') : null;
  };
  document.addEventListener('pointerdown', trackSelect, true);
  const themeObserver = new MutationObserver(schedule);
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-mantine-color-scheme', 'data-editor-appearance', 'data-editor-custom-color'] });
  sync();
  addEventListener('pagehide', () => {
    cancelAnimationFrame(sceneFrame);
    removeEventListener('resize', invalidateEditorBackdrop);
    sceneVisibility.disconnect();
    observer.disconnect();
    themeObserver.disconnect();
    document.removeEventListener('focusin', schedule);
    document.removeEventListener('change', schedule);
    document.removeEventListener('pointerdown', trackSelect, true);
    root.unmount();
    mount.remove();
  }, { once: true });
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, { once: true });
else start();
