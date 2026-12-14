/* Safari Web Extension background script. No disk storage, cookies, or history. */
const apiBase = self.TAOLENS_API_BASE;
const runtime = (typeof browser !== "undefined" ? browser : chrome).runtime;

async function translate(text) {
  if (!apiBase || apiBase.includes("YOUR-TAOLENS-API-DOMAIN")) {
    throw new Error("TaoLens chưa được cấu hình máy chủ dịch HTTPS.");
  }
  const response = await fetch(`${apiBase}/api/translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    cache: "no-store",
    credentials: "omit",
    referrerPolicy: "no-referrer",
    body: JSON.stringify({ text: String(text).slice(0, 450) })
  });
  if (!response.ok) throw new Error(`Translation service: ${response.status}`);
  const result = await response.json();
  if (typeof result.translation !== "string" || !result.translation.trim()) {
    throw new Error("Máy chủ không trả về bản dịch.");
  }
  return result.translation;
}

runtime.onMessage.addListener((message) => {
  if (message?.type !== "TAOLENS_TRANSLATE") return undefined;
  return translate(message.text).then(
    translation => ({ ok: true, translation }),
    error => ({ ok: false, error: error.message || "Translation failed" })
  );
});
