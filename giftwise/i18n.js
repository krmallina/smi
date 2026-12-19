// Giftwise member pages: languages. English text is the message key; each catalog (i18n-<lang>.js) maps it to that
// language, with {name} placeholders. A text missing from a catalog shows in English. Dates, money and relative times
// are formatted for the chosen language. Messages from the server (a rule's refusal, an error) stay in English.
"use strict";
window.GIFTWISE_I18N = window.GIFTWISE_I18N || {};
const LANGS = { en: { name: "English", locale: "en-US" }, es: { name: "Español", locale: "es" }, fr: { name: "Français", locale: "fr" } };
const LANG_KEY = "giftwise:lang";

function pickLang() {
  const saved = localStorage.getItem(LANG_KEY);
  if (saved && LANGS[saved]) return saved;
  for (const l of navigator.languages || [navigator.language || "en"]) {
    const base = String(l).toLowerCase().split("-")[0];
    if (LANGS[base]) return base;
  }
  return "en";
}
let LANG = pickLang();
const LOCALE = () => LANGS[LANG].locale;

/** The text in the chosen language, with {placeholders} filled. Plain text: escape it before putting it in HTML. */
function t(s, vars) {
  const cat = window.GIFTWISE_I18N[LANG] || {};
  let out = LANG === "en" ? s : (cat[s] || s);
  if (vars) out = out.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m));
  return out;
}
/** One of two texts by count: tn("{n} person", "{n} people", n). French takes the singular for 0 and 1 as well. */
const tn = (one, other, n, vars) => {
  const x = Math.abs(Number(n) || 0);
  return t((LANG === "fr" ? x < 2 : x === 1) ? one : other, { n, ...(vars || {}) });
};

function setLang(l) {
  if (!LANGS[l]) return;
  LANG = l; localStorage.setItem(LANG_KEY, l);
  document.documentElement.lang = l;
}
document.documentElement.lang = LANG;

const langPicker = id => `<select id="${id}" aria-label="${t("Language")}" class="lang">${Object.entries(LANGS)
  .map(([k, v]) => `<option value="${k}" ${k === LANG ? "selected" : ""}>${v.name}</option>`).join("")}</select>`;
