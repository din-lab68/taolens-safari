(() => {
  const runtime = (typeof browser !== "undefined" ? browser : chrome).runtime;
  const pending = new Map(); // in-memory only; no persistent or disk cache
  const chinesePattern = /[\u3400-\u4dbf\u4e00-\u9fff]/;
  const clean = value => String(value || "").replace(/\s+/g, " ").trim();

  function isChinese(value) { return chinesePattern.test(value || ""); }

  function translate(value) {
    const text = clean(value);
    if (!text || !isChinese(text)) return Promise.resolve(null);
    if (pending.has(text)) return pending.get(text);
    const task = Promise.resolve(runtime.sendMessage({ type: "TAOLENS_TRANSLATE", text: text.slice(0, 450) }))
      .then(result => {
        if (!result?.ok) throw new Error(result?.error || "Translation failed");
        return result.translation;
      })
      .finally(() => pending.delete(text));
    pending.set(text, task);
    return task;
  }

  window.TaoLensTranslator = { translate, isChinese, clean };
})();
