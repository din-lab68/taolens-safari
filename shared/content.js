(() => {
  if (window.__taolensInstalled) return;
  window.__taolensInstalled = true;

  const PANEL_ID = "taolens-panel";
  const STYLE_ID = "taolens-style";
  const TRANSLATION = "taolens-translation";
  const HIDDEN = "taolens-original-hidden";
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEXTAREA", "INPUT", "SELECT", "OPTION", "BUTTON", "SVG", "CANVAS", "IFRAME"]);
  let enabled = true;                 // auto-translate as soon as the extension is enabled for this site
  let mode = "bilingual";            // bilingual | vi | zh
  let observer = null;
  let queue = [];
  let working = false;
  const seen = new WeakSet();
  const pendingElements = new WeakSet();

  function addStyle() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
      .${TRANSLATION}{display:block!important;margin:3px 0 6px!important;padding:2px 6px!important;border-left:2px solid #a34f37!important;background:rgba(247,239,229,.94)!important;color:#713b2d!important;font:500 13px/1.45 -apple-system,BlinkMacSystemFont,sans-serif!important;white-space:normal!important;overflow-wrap:anywhere!important;}
      .${HIDDEN}{display:none!important}
      #${PANEL_ID}{position:fixed!important;z-index:2147483647!important;right:10px!important;bottom:calc(14px + env(safe-area-inset-bottom))!important;display:flex!important;align-items:center!important;gap:6px!important;padding:7px!important;border:1px solid #ddc9b9!important;border-radius:13px!important;background:#fffaf4!important;color:#35251f!important;box-shadow:0 3px 16px #0002!important;font:12px -apple-system,BlinkMacSystemFont,sans-serif!important;max-width:calc(100vw - 20px)!important;}
      #${PANEL_ID} button{appearance:none!important;border:0!important;border-radius:9px!important;padding:8px 9px!important;background:#984b35!important;color:#fff!important;font:600 12px -apple-system,BlinkMacSystemFont,sans-serif!important;white-space:nowrap!important;}
      #${PANEL_ID} button.secondary{background:#eee5dc!important;color:#49352d!important}
      #${PANEL_ID} .brand{font-weight:800!important;white-space:nowrap!important}
      #${PANEL_ID} .status{font-size:10px!important;color:#75665d!important;white-space:nowrap!important}
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  function panel() {
    if (document.getElementById(PANEL_ID)) return;
    const el = document.createElement("div");
    el.id = PANEL_ID;
    el.innerHTML = `<span class="brand">淘 TaoLens</span><span class="status"></span><button type="button" class="switch">Tắt dịch</button><button type="button" class="mode secondary">Song ngữ</button>`;
    el.querySelector(".switch").addEventListener("click", () => setEnabled(!enabled));
    el.querySelector(".mode").addEventListener("click", cycleMode);
    document.documentElement.appendChild(el);
    updatePanel();
  }

  function updatePanel() {
    const el = document.getElementById(PANEL_ID);
    if (!el) return;
    el.querySelector(".status").textContent = enabled ? "Tự dịch ON" : "Tự dịch OFF";
    el.querySelector(".switch").textContent = enabled ? "Tắt dịch" : "Bật dịch";
    el.querySelector(".mode").textContent = mode === "bilingual" ? "Song ngữ" : mode === "vi" ? "Tiếng Việt" : "Tiếng Trung";
  }

  function applyMode() {
    document.querySelectorAll(`.${TRANSLATION}`).forEach(node => { node.style.display = mode === "zh" ? "none" : "block"; });
    document.querySelectorAll(`.${HIDDEN}`).forEach(node => { node.classList.toggle(HIDDEN, mode !== "vi"); });
    updatePanel();
  }

  function cycleMode() {
    mode = mode === "bilingual" ? "vi" : mode === "vi" ? "zh" : "bilingual";
    applyMode();
  }

  function restore() {
    document.querySelectorAll(`.${TRANSLATION}`).forEach(node => node.remove());
    document.querySelectorAll(`.${HIDDEN}`).forEach(node => node.classList.remove(HIDDEN));
    queue = [];
  }

  function setEnabled(value) {
    enabled = value;
    if (enabled) { scan(document.body); startObserver(); }
    else { stopObserver(); restore(); }
    updatePanel();
  }

  function stopObserver() { if (observer) observer.disconnect(); observer = null; }

  function shouldSkip(el) {
    return !el || SKIP.has(el.tagName) || el.closest(`#${PANEL_ID}`) || el.closest(`.${TRANSLATION}`) || el.closest("[contenteditable='true']");
  }

  function candidateText(el) {
    if (shouldSkip(el) || el.children.length > 4) return "";
    // Translate leaf-like text blocks to avoid duplicating a parent and its children.
    if ([...el.children].some(child => (child.innerText || child.textContent || "").trim().length)) return "";
    const text = (el.innerText || el.textContent || "").replace(/\s+/g, " ").trim();
    if (text.length < 2 || text.length > 180 || !window.TaoLensTranslator.isChinese(text)) return "";
    return text;
  }

  function candidates(root) {
    const selector = "h1,h2,h3,h4,p,li,a,span,strong,b,em,label,div";
    const result = [];
    if (root.nodeType === Node.ELEMENT_NODE && root.matches?.(selector)) result.push(root);
    if (root.querySelectorAll) result.push(...root.querySelectorAll(selector));
    return result;
  }

  function scan(root) {
    if (!enabled || !root) return;
    for (const el of candidates(root)) {
      if (seen.has(el) || pendingElements.has(el)) continue;
      const text = candidateText(el);
      if (!text) continue;
      pendingElements.add(el);
      queue.push({ el, text });
    }
    processQueue();
  }

  async function processQueue() {
    if (working || !enabled) return;
    working = true;
    try {
      while (queue.length && enabled) {
        const item = queue.shift();
        if (!item.el.isConnected) continue;
        seen.add(item.el);
        try {
          const vi = await window.TaoLensTranslator.translate(item.text);
          if (!vi || !item.el.isConnected || !enabled) continue;
          if (item.el.nextElementSibling?.classList.contains(TRANSLATION)) continue;
          const translated = document.createElement("span");
          translated.className = TRANSLATION;
          translated.textContent = vi;
          item.el.insertAdjacentElement("afterend", translated);
          if (mode === "vi") item.el.classList.add(HIDDEN);
          applyMode();
        } catch (error) {
          console.debug("TaoLens: translation skipped", error?.message || error);
        }
      }
    } finally {
      working = false;
      if (queue.length && enabled) processQueue();
    }
  }

  function startObserver() {
    if (observer || !document.body) return;
    observer = new MutationObserver(records => {
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (node.nodeType === Node.ELEMENT_NODE && node.id !== PANEL_ID && !node.classList?.contains(TRANSLATION)) scan(node);
        }
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  function boot() {
    addStyle();
    panel();
    if (enabled) { startObserver(); scan(document.body); }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot, { once: true });
  else boot();
})();
