/* Browser-local preferences, attached to Viser's native reactive stores. */
(() => {
  document.title = "HuskyDuck 动作编辑器";
  const key = "xgoduck.motion-editor.preferences.v1";
  const booleanKeys = ["showStats", "logCamera", "enableOrbitCrosshair", "dark_mode", "show_logo"];
  const dprs = [null, 0.5, 1, 1.5, 2];
  const bound = new WeakSet();
  let guiStore;
  function validate(value) {
    const result = {};
    if (!value || typeof value !== "object" || Array.isArray(value)) return result;
    for (const name of booleanKeys) {
      if (typeof value[name] === "boolean") result[name] = value[name];
    }
    if (Object.hasOwn(value, "fixedDpr") && dprs.includes(value.fixedDpr)) result.fixedDpr = value.fixedDpr;
    return result;
  }
  let saved = {};
  try { saved = validate(JSON.parse(localStorage.getItem(key))); } catch { /* Storage may be disabled. */ }
  function save(value) {
    const next = { ...saved, ...validate(value) };
    if (JSON.stringify(next) === JSON.stringify(saved)) return;
    saved = next;
    try { localStorage.setItem(key, JSON.stringify(saved)); } catch { /* Keep current settings usable. */ }
  }
  function attachHeightGrip() {
    const panel = document.querySelector('[data-testid="floating-panel"]:has(#motion-editor-style)');
    if (!panel || panel.querySelector(".editor-height-grip")) return;
    const grip = document.createElement("div");
    grip.className = "editor-height-grip";
    grip.title = "拖动调整面板高度";
    grip.setAttribute("aria-label", "调整面板高度");
    panel.appendChild(grip);
    grip.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      event.stopPropagation();
      const scroll = panel.querySelector(".mantine-ScrollArea-root:has(#motion-editor-style)");
      if (!scroll || scroll.getBoundingClientRect().height === 0) return;
      const bounds = panel.getBoundingClientRect();
      const chrome = bounds.height - scroll.getBoundingClientRect().height;
      const startY = event.clientY;
      const maximum = Math.max(260, window.innerHeight - bounds.top - 16);
      grip.setPointerCapture(event.pointerId);
      const move = (next) => {
        if (next.pointerId !== event.pointerId) return;
        const height = Math.max(260, Math.min(maximum, bounds.height + next.clientY - startY));
        panel.style.setProperty("--editor-content-height", `${height - chrome}px`);
      };
      const end = (next) => {
        if (next.pointerId !== event.pointerId) return;
        grip.removeEventListener("pointermove", move);
        grip.removeEventListener("pointerup", end);
        grip.removeEventListener("pointercancel", end);
        if (grip.hasPointerCapture(event.pointerId)) grip.releasePointerCapture(event.pointerId);
      };
      grip.addEventListener("pointermove", move);
      grip.addEventListener("pointerup", end);
      grip.addEventListener("pointercancel", end);
    });
  }
  // Native Viser resizes width only. Add a height grip to the editor's panel.
  let scheduled = false;
  new MutationObserver(() => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; attachHeightGrip(); });
  }).observe(document.documentElement, { childList: true, subtree: true });
  window.XgoDuckPreferences = {
    bindDevStore(store) {
      if (bound.has(store)) return store;
      bound.add(store);
      const params = new URLSearchParams(location.search);
      const restored = {};
      for (const name of ["showStats", "fixedDpr", "logCamera", "enableOrbitCrosshair"]) {
        if (Object.hasOwn(saved, name) && !params.has(name)) restored[name] = saved[name];
      }
      store.set(restored);
      store.subscribe(() => save(store.get()));
      return store;
    },
    bindGuiStore(store) {
      guiStore = store;
      if (bound.has(store)) return;
      bound.add(store);
      let previous = store.get().theme;
      store.subscribe(() => {
        const theme = store.get().theme;
        if (theme === previous) return;
        previous = theme;
        save({ dark_mode: theme.dark_mode, show_logo: theme.show_logo });
      });
    },
    restoreTheme(theme) {
      const restored = { ...theme };
      for (const name of ["dark_mode", "show_logo"]) {
        if (Object.hasOwn(saved, name)) restored[name] = saved[name];
      }
      if (new URLSearchParams(location.search).has("hideViserLogo")) restored.show_logo = false;
      return restored;
    },
    setTheme(dark) {
      save({ dark_mode: dark });
      // Client and broadcast queues may arrive in either order.
      if (guiStore) guiStore.set({ theme: { ...guiStore.get().theme, dark_mode: dark } });
    },
  };
})();
