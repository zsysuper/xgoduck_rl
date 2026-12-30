/* Browser-local preferences, attached to Viser's native reactive stores. */
(() => {
  document.title = "HuskyDuck 动作编辑器";
  const key = "xgoduck.motion-editor.preferences.v1";
  const booleanKeys = ["showStats", "logCamera", "enableOrbitCrosshair", "dark_mode", "show_logo", "wide_panel"];
  const dprs = [null, 0.5, 1, 1.5, 2];
  const bound = new WeakSet();
  let guiStore;
  let guiViewer;
  let sceneRevision = 0;
  const sceneMatrices = new Map();
  let sceneNodes = {};
  let sceneCanvas;
  let sceneCanvasState = '';
  // Compare the rendered scene, not incoming pose messages: the robot often
  // receives identical poses, and camera damping continues after pointerup.
  function readSceneRevision() {
    if (!guiViewer) return sceneRevision;
    const current = guiViewer.mutable.current;
    let changed = false;
    const seen = new Set();
    const matrix = (key, object, values) => {
      if (!values) return;
      seen.add(key);
      const before = sceneMatrices.get(key);
      if (before?.object === object && before.values.length === values.length
          && values.every((value, index) => value === before.values[index])) return;
      sceneMatrices.set(key, { object, values: Array.from(values) });
      changed = true;
    };
    matrix('camera/world', current.camera, current.camera?.matrixWorld.elements);
    matrix('camera/projection', current.camera, current.camera?.projectionMatrix.elements);
    for (const [name, node] of Object.entries(current.nodeRefFromName)) {
      if (node) matrix(`node/${name}`, node, node.matrixWorld.elements);
    }
    for (const key of sceneMatrices.keys()) if (!seen.has(key)) {
      sceneMatrices.delete(key);
      changed = true;
    }
    const nodes = guiViewer.useSceneTree.getAll();
    const names = Object.keys(nodes);
    if (names.length !== Object.keys(sceneNodes).length
        || names.some((name) => nodes[name] !== sceneNodes[name])) {
      sceneNodes = { ...nodes };
      changed = true;
    }
    // Viser fades its canvas from 5% to full opacity after the environment
    // loads. The scene can already be still while that fade is in progress.
    const canvas = current.canvas;
    const canvasState = `${canvas?.width}/${canvas?.height}/${canvas?.style.opacity}`;
    if (canvas !== sceneCanvas || canvasState !== sceneCanvasState) {
      sceneCanvas = canvas;
      sceneCanvasState = canvasState;
      changed = true;
    }
    if (changed) sceneRevision++;
    return sceneRevision;
  }
  const restoredAppearance = new Set();
  const appearances = ["浅色", "深色", "暗色", "橙色", "粉色", "自定义"];
  const validColor = (value) => Array.isArray(value) && value.length === 3
    && value.every((c) => Number.isInteger(c) && c >= 0 && c <= 255);
  const darkPalette = (appearance) => appearance === "自定义"
    ? customColor().reduce((luma, c, i) => luma + c * [0.2126, 0.7152, 0.0722][i], 0) / 255 < 0.42
    : appearance === "深色" || appearance === "暗色";
  const frameLabels = new Set([
    "帧名称", "帧时间 (s)", "帧列表", "跳转到帧", "上一帧", "下一帧",
    "应用修改", "还原修改", "插入姿态", "复制帧", "删除帧", "撤销删除", "恢复站立",
    "左脚接触", "右脚接触", "循环起始帧", "循环结束帧", "目标速度 (m/s)",
    "机身高度 (m)", "每周期采样帧数", "接触阈值 (mm)", "导出训练 NPZ",
  ]);
  const composing = new WeakSet();
  const sizedTabs = new WeakSet();
  function labelColorControl() {
    document.querySelectorAll('.mantine-ColorInput-input').forEach((input) => {
      const label = input.closest('.mantine-Flex-root')?.querySelector('label');
      if (label?.textContent === '自定义颜色') {
        input.id = label.htmlFor;
        input.setAttribute('aria-label', '自定义颜色');
      }
    });
  }
  function stabilizeTabs() {
    document.querySelectorAll('.mantine-Tabs-root').forEach((tabs) => {
      if (!tabs.closest('[data-testid="floating-panel"]:has(#motion-editor-style)')
          || sizedTabs.has(tabs)) return;
      sizedTabs.add(tabs);
      const panels = Array.from(tabs.querySelectorAll(':scope > .mantine-Tabs-panel'));
      let tallest = 0;
      const measure = () => {
        // Keep the largest visited content height. Shorter tabs then retain the
        // same scroll range; switching cannot clamp scrollTop and move the view.
        const height = Math.ceil(Math.max(0, ...panels.map((panel) => panel.getBoundingClientRect().height)));
        if (height <= tallest) return;
        tallest = height;
        tabs.style.setProperty('--editor-tab-height', `${height}px`);
      };
      const observer = new ResizeObserver(() => {
        if (!tabs.isConnected) { observer.disconnect(); return; }
        measure();
      });
      panels.forEach((panel) => observer.observe(panel));
      measure();
    });
  }
  function frameForm(target) {
    if (!(target instanceof Element)) return null;
    const form = target.closest("form");
    return form?.querySelector("#editor-frame-fields-marker") ? form : null;
  }
  document.addEventListener("compositionstart", (event) => {
    if (frameForm(event.target)) composing.add(event.target);
  });
  document.addEventListener("compositionend", (event) => composing.delete(event.target));
  document.addEventListener("keydown", (event) => {
    const form = frameForm(event.target);
    if (!form) return;
    if (event.isComposing || composing.has(event.target)) return;
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      Array.from(form.querySelectorAll("button"))
        .find((button) => button.textContent.trim() === "还原修改")?.click();
    }
  }, true);
  document.addEventListener("submit", (event) => {
    const form = frameForm(event.target);
    if (form && Array.from(form.querySelectorAll("input")).some((input) => composing.has(input))) {
      event.preventDefault();
      event.stopPropagation();
    }
  }, true);
  document.addEventListener("focusout", (event) => {
    const form = frameForm(event.target);
    if (!form || !(event.target instanceof HTMLInputElement)
        || composing.has(event.target) || form.contains(event.relatedTarget)) return;
    form.requestSubmit();
  });
  function decorateFrameControls() {
    const marker = document.querySelector("#editor-frame-list-marker");
    const wrapper = marker?.parentElement.nextElementSibling;
    const editable = document.querySelector(".editor-frame-summary")?.dataset.editable === "true";
    wrapper?.querySelectorAll("button").forEach((button) => {
      // Viser's button group rejects disabled=True on the Python API.
      button.disabled = !editable;
      button.setAttribute("aria-pressed", String(button.textContent.trim().startsWith("●")));
    });
    const form = document.querySelector("#editor-frame-fields-marker")?.closest("form");
    if (!form) return;
    const invalid = form.querySelector('[data-error="true"]');
    form.querySelectorAll("input").forEach((input) => {
      const row = input.closest(".mantine-Flex-root");
      const label = row?.querySelector("label");
      if (label) {
        input.id = label.htmlFor;
        input.setAttribute("aria-invalid", String(Boolean(invalid)));
        input.setAttribute("aria-describedby", "editor-frame-feedback");
        if (label.textContent === "帧时间 (s)") input.inputMode = "decimal";
      }
    });
    const feedback = form.querySelector(".editor-frame-feedback");
    if (feedback) feedback.id = "editor-frame-feedback";
  }
  function validate(value) {
    const result = {};
    if (!value || typeof value !== "object" || Array.isArray(value)) return result;
    for (const name of booleanKeys) {
      if (typeof value[name] === "boolean") result[name] = value[name];
    }
    if (Object.hasOwn(value, "fixedDpr") && dprs.includes(value.fixedDpr)) result.fixedDpr = value.fixedDpr;
    if (appearances.includes(value.appearance)) result.appearance = value.appearance;
    if (validColor(value.custom_color)) result.custom_color = value.custom_color;
    return result;
  }
  let saved = {};
  try { saved = validate(JSON.parse(localStorage.getItem(key))); } catch { /* Storage may be disabled. */ }
  function palette() {
    return saved.appearance || (saved.dark_mode === false ? "浅色" : "深色");
  }
  function customColor() { return saved.custom_color || [143, 177, 212]; }
  function applyPalette(appearance) {
    const color = '#' + customColor().map((c) => c.toString(16).padStart(2, '0')).join('');
    document.documentElement.dataset.editorCustomColor = color;
    document.documentElement.style.setProperty('--editor-custom-color', color);
    document.documentElement.dataset.editorAppearance = appearance;
  }
  applyPalette(palette());
  function restoreAppearanceControl() {
    if (!guiViewer || !document.querySelector('#motion-editor-ready')) return;
    for (const [uuid, config] of Object.entries(guiViewer.useGuiConfig.getAll())) {
      const label = config?.props?.label;
      if (!["外观", "自定义颜色"].includes(label) || restoredAppearance.has(uuid)) continue;
      restoredAppearance.add(uuid);
      const value = label === "外观" ? palette() : customColor();
      if (JSON.stringify(config.value) === JSON.stringify(value)) continue;
      guiViewer.guiActions.updateGuiProps(uuid, { value });
      guiViewer.mutable.current.sendMessage({ type: "GuiUpdateMessage", uuid, updates: { value } });
    }
  }
  function save(value) {
    const next = { ...saved, ...validate(value) };
    if (JSON.stringify(next) === JSON.stringify(saved)) return;
    saved = next;
    try { localStorage.setItem(key, JSON.stringify(saved)); } catch { /* Keep current settings usable. */ }
  }
  const wideViewport = window.matchMedia("(min-width: 900px)");
  function applyPanelLayout() {
    const wide = saved.wide_panel === true && wideViewport.matches;
    document.documentElement.dataset.editorLayout = wide ? "wide" : "vertical";
    const button = document.querySelector(".editor-layout-toggle");
    if (button) {
      button.textContent = wide ? "纵向面板" : "横屏面板";
      button.setAttribute("aria-pressed", String(wide));
      button.disabled = !wideViewport.matches;
      button.title = wideViewport.matches ? "切换控制面板布局" : "窗口加宽后可使用横屏面板";
    }
    const panel = document.querySelector('[data-testid="floating-panel"]:has(#motion-editor-style)');
    if (!panel) return;
    // Width changes must not leave a previously dragged panel off-screen.
    const rect = panel.getBoundingClientRect();
    const left = Math.max(12, Math.min(rect.left, window.innerWidth - rect.width - 12));
    if (Math.abs(left - rect.left) > 1) {
      panel.style.left = `${left}px`;
      panel.style.right = "auto";
    }
  }
  function attachPanelLayout() {
    for (const [marker, name] of [["editor-controls-column", "controls"], ["editor-angles-column", "angles"]]) {
      const column = document.getElementById(marker)?.closest(".mantine-Paper-root[data-with-border]");
      if (column && !column.classList.contains("editor-layout-column")) {
        column.classList.add("editor-layout-column", `editor-layout-${name}`);
        column.parentElement.classList.add("editor-layout-grid");
        column.setAttribute("role", "region");
        column.setAttribute("aria-label", name === "controls" ? "回放与帧数据" : "关节角度");
        column.tabIndex = 0;
      }
    }
    const panel = document.querySelector('[data-testid="floating-panel"]:has(#motion-editor-style)');
    const handle = panel?.querySelector('[data-testid="floating-panel-handle"]');
    if (!handle || handle.querySelector(".editor-layout-toggle")) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "editor-layout-toggle";
    button.addEventListener("pointerdown", (event) => event.stopPropagation());
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      save({ wide_panel: !(saved.wide_panel === true) });
      panel.querySelector(".mantine-ScrollArea-viewport")?.scrollTo(0, 0);
      panel.querySelectorAll(".editor-layout-column").forEach((column) => column.scrollTo(0, 0));
      applyPanelLayout();
    });
    handle.appendChild(button);
    applyPanelLayout();
  }
  window.addEventListener("resize", applyPanelLayout);
  applyPanelLayout();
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
    requestAnimationFrame(() => {
      scheduled = false; attachPanelLayout(); attachHeightGrip(); decorateFrameControls(); labelColorControl(); stabilizeTabs(); restoreAppearanceControl();
    });
  }).observe(document.documentElement, { childList: true, subtree: true });
  window.XgoDuckPreferences = {
    readSceneRevision,
    sendGuiMessage(viewer, message, fallback) {
      const label = viewer.useGuiConfig.get(message.uuid)?.props?.label;
      if (label === "外观" && appearances.includes(message.updates?.value)) {
        window.XgoDuckPreferences.setAppearance(message.updates.value);
      }
      if (label === "自定义颜色" && validColor(message.updates?.value)) {
        window.XgoDuckPreferences.setCustomColor(message.updates.value);
      }
      // The native shared throttle retains only one pending message. Frame
      // fields and commands must arrive in order, including the final keystroke.
      if (message.type === "GuiFormSubmitMessage" || message.type === "GuiFormDirtyMessage"
          || frameLabels.has(label) || label === "外观" || label === "自定义颜色") {
        viewer.mutable.current.sendMessage(message);
      } else {
        fallback(message);
      }
    },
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
    bindGuiStore(store, viewer) {
      guiStore = store;
      guiViewer = viewer;
      queueMicrotask(restoreAppearanceControl);
      if (bound.has(store)) return;
      bound.add(store);
      let previous = store.get().theme;
      store.subscribe(() => {
        // addGui publishes the GUI order before the keyed config. Restore after
        // that update completes, even if its DOM was already rendered earlier.
        queueMicrotask(restoreAppearanceControl);
        const theme = store.get().theme;
        if (theme === previous) return;
        previous = theme;
        if (theme.dark_mode !== darkPalette(palette())) {
          const appearance = theme.dark_mode ? "深色" : "浅色";
          save({ appearance });
          applyPalette(appearance);
        }
        save({ dark_mode: theme.dark_mode, show_logo: theme.show_logo });
      });
    },
    restoreTheme(theme) {
      const restored = { ...theme };
      for (const name of ["dark_mode", "show_logo"]) {
        if (Object.hasOwn(saved, name)) restored[name] = saved[name];
      }
      if (saved.appearance) restored.dark_mode = darkPalette(saved.appearance);
      if (new URLSearchParams(location.search).has("hideViserLogo")) restored.show_logo = false;
      return restored;
    },
    setTheme(dark) {
      save({ dark_mode: dark });
      // Client and broadcast queues may arrive in either order.
      if (guiStore) guiStore.set({ theme: { ...guiStore.get().theme, dark_mode: dark } });
    },
    setAppearance(appearance) {
      if (!appearances.includes(appearance)) return;
      save({ appearance, dark_mode: darkPalette(appearance) });
      applyPalette(appearance);
      this.setTheme(darkPalette(appearance));
    },
    setCustomColor(value) {
      if (!validColor(value)) return;
      save({ custom_color: value });
      applyPalette(palette());
      if (palette() === "自定义") this.setTheme(darkPalette("自定义"));
    },
  };
})();
