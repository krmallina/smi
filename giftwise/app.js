// Giftwise member pages: plain JavaScript over the app's REST APIs (no build step).
// Every read is GET /api/objects/{type}; every change is an action: checked first (preview), then confirmed by the
// person, then run through the app's pipeline with its rules. Nothing is saved without a confirmation.
// Every text goes through t() (i18n.js): English is the key, catalogs hold Spanish and French.
"use strict";
const API = (window.GIFTWISE_API || "").replace(/\/$/, "");
const KEY = "giftwise:" + location.pathname;          // each published copy keeps its own sign-in
const $ = (s, el = document) => el.querySelector(s);
const esc = v => String(v == null ? "" : v).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const tx = (s, vars) => esc(t(s, vars));            // a translated text, safe in HTML
const money = (n, cur = "USD") => (Number(n) || 0).toLocaleString(LOCALE(), { style: "currency", currency: cur || "USD", maximumFractionDigits: 0 });
const pct = (a, b) => b ? Math.min(100, Math.round(100 * (Number(a) || 0) / Number(b))) : 0;
const ago = d => {
  if (!d) return "";
  const s = (Date.now() - new Date(d).getTime()) / 1000;
  const rt = new Intl.RelativeTimeFormat(LOCALE(), { numeric: "auto" });
  if (s < 3600) return t("just now");
  if (s < 86400) return rt.format(-Math.floor(s / 3600), "hour");
  if (s < 7 * 86400) return rt.format(-Math.floor(s / 86400), "day");
  if (s < 30 * 86400) return rt.format(-Math.floor(s / 604800), "week");
  return new Date(d).toLocaleDateString(LOCALE());
};
const day = d => d ? new Date(String(d).slice(0, 10) + "T12:00:00").toLocaleDateString(LOCALE(), { month: "long", day: "numeric" }) : "";

// ---------------------------------------------------------------- sign-in providers: the popup's answer
// A provider sends the person back to this page in its popup with the ID token in the address's fragment; the popup
// hands it to the page that opened it and closes. Nothing else runs in the popup.
(function providerReturn() {
  const h = new URLSearchParams(location.hash.replace(/^#/, ""));
  if (!window.opener || !(h.has("id_token") || h.has("error"))) return;
  try {
    window.opener.postMessage({ giftwiseSso: true, state: h.get("state"), id_token: h.get("id_token"),
      error: h.get("error_description") || h.get("error") }, location.origin);
  } finally { window.close(); }
  throw new Error("sign-in popup closed");   // stop here: this window is only the provider's return
})();

// ---------------------------------------------------------------- session and API
let session = null;
try { session = JSON.parse(localStorage.getItem(KEY) || "null"); } catch { session = null; }
const me = () => session && session.user;
// The person's language is kept on their profile (GiftProfile.language): chosen here, it follows them when they sign in
// elsewhere. Saved quietly through the profile's own action; the pages already show the new language.
async function saveLang() {
  if (!me()) return;
  try {
    const p = await one("GiftProfile", { user_id: me().id });
    if (p && p.language !== LANG)
      await api("/actions/update_account_settings", { input: { profile_id: p.profile_id, email_notifications: !!p.email_notifications, language: LANG } });
  } catch { /* the choice still holds on this device */ }
}
async function adoptLang() {
  try {
    const p = await one("GiftProfile", { user_id: me().id });
    if (p && p.language && p.language !== LANG && !localStorage.getItem(LANG_KEY)) { setLang(p.language); route(); }
    else if (p && !p.language) saveLang();
  } catch { /* keep the device's language */ }
}
function signOut() { session = null; localStorage.removeItem(KEY); go("#/"); }
function signedIn(r) {
  session = { token: r.token, user: r.user }; localStorage.setItem(KEY, JSON.stringify(session));
  adoptLang();
  if (r.new_account) { sessionStorage.removeItem(KEY + ":next"); go("#/profile"); return; }
  const next = sessionStorage.getItem(KEY + ":next"); sessionStorage.removeItem(KEY + ":next");
  go(next || "#/dashboard");
}

async function api(path, body) {
  const headers = { "Content-Type": "application/json" };
  if (session) headers.Authorization = "Bearer " + session.token;
  let r;
  try {
    r = await fetch(API + "/api" + path, { method: body === undefined ? "GET" : "POST", headers,
      body: body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new Error(t("Giftwise can't be reached right now. Check your connection and try again."));
  }
  const j = await r.json().catch(() => ({}));
  if (r.status === 401 && session && !path.startsWith("/auth/")) { signOut(); throw new Error(t("Please sign in again.")); }
  if (!r.ok && r.status !== 422) throw new Error(j.message || j.error || t("Request failed ({status})", { status: r.status }));
  return j;
}
const list = async (type, where, q, { edit = false } = {}) => {
  const p = new URLSearchParams(edit ? { translations: "1" } : { lang: LANG });
  if (q) p.set("q", q);
  if (where && Object.keys(where).length) p.set("where", JSON.stringify(where));
  const s = p.toString();
  const r = await api(`/objects/${type}?${s}`);
  if (r.labels) lookups[type] = r.labels;
  return r.rows || [];
};
const lookups = {};   // object -> field -> value -> label, in the chosen language (the model's enum_labels)
const label = (type, field, v, fallback) => ((lookups[type] || {})[field] || {})[v] || (fallback ? t(fallback) : v);
const one = async (type, where, opts) => (await list(type, where, null, opts))[0] || null;
// Translations a person adds to their own text, in the languages other than the one they write in (the app's first).
const OTHER_LANGS = () => Object.keys(LANGS).filter(l => l !== "en");
function translationFields(rec, fields) {
  const tr = (rec && rec._i18n) || {};
  return `<details class="translations"><summary class="small">${tx("Add translations (optional)")}</summary>
    <p class="small muted">${tx("People who read Giftwise in another language see these instead.")}</p>
    ${OTHER_LANGS().map(l => fields.map(([f, lbl, area]) => `<div class="field"><label for="tr-${f}-${l}">${tx(lbl)} · ${esc(LANGS[l].name)}</label>
      ${area ? `<textarea id="tr-${f}-${l}" data-tr="${f}" data-l="${l}">${esc((tr[f] || {})[l] || "")}</textarea>`
             : `<input id="tr-${f}-${l}" data-tr="${f}" data-l="${l}" value="${esc((tr[f] || {})[l] || "")}" />`}</div>`).join("")).join("")}</details>`;
}
/** The translations typed in, as the action's _i18n (an emptied box removes that translation). */
function translationsIn(view) {
  const out = {};
  view.querySelectorAll("[data-tr]").forEach(el => { (out[el.dataset.tr] = out[el.dataset.tr] || {})[el.dataset.l] = el.value.trim(); });
  return out;
}

/** Run an action the way people expect: check it, show what will happen, and only run it once they confirm.
 *  `summary` is the plain-language line shown in the confirmation. Resolves with the result, or null if cancelled. */
function act(cap, input, summary, { confirmLabel = t("Confirm"), quiet = false } = {}) {
  return new Promise(resolve => {
    const box = document.createElement("div");
    box.className = "confirm stack"; box.setAttribute("role", "dialog");
    box.innerHTML = `<b>${esc(summary)}</b><div class="small muted">${tx("Checking…")}</div>`;
    const host = $("#confirm-host") || $("#view");
    host.prepend(box); box.scrollIntoView({ block: "nearest" });
    const done = v => { box.remove(); resolve(v); };
    const closeWith = html => {
      box.innerHTML = html + `<div class="row"><button class="btn ghost" data-x>${tx("Close")}</button></div>`;
      $("[data-x]", box).onclick = () => done(null);
    };
    api(`/actions/${cap}`, { input, preview: true }).then(pv => {
      if (pv.status !== "preview") {
        closeWith(`<b>${esc(summary)}</b><div class="err">${esc(pv.message || t("This can't be done right now."))}</div>`);
        return;
      }
      const needs = (pv.approvals_required || []).map(a => a.role).join(", ");
      box.innerHTML = `<b>${esc(summary)}</b>
        ${needs ? `<div class="small muted">${tx("Someone needs to approve this first ({who}).", { who: needs })}</div>` : ""}
        <div class="row"><button class="btn" data-ok>${esc(confirmLabel)}</button>
        <button class="btn ghost" data-x>${tx("Cancel")}</button></div>`;
      $("[data-x]", box).onclick = () => { done(null); toast(t("Cancelled — nothing was saved.")); };
      $("[data-ok]", box).onclick = async () => {
        box.innerHTML = `<b>${esc(summary)}</b><div class="small muted">${tx("Saving…")}</div>`;
        try {
          const r = await api(`/actions/${cap}`, { input });
          if (r.status === "executed" || r.status === "pending_approval") {
            if (!quiet) toast(r.status === "executed" ? t("Saved.") : t("Sent for approval."));
            done(r);
          } else {
            closeWith(`<b>${esc(summary)}</b><div class="err">${esc(r.message || r.status)}</div>`);
          }
        } catch (e) { closeWith(`<div class="err">${esc(e.message)}</div>`); }
      };
    }).catch(e => closeWith(`<div class="err">${esc(e.message)}</div>`));
  });
}

function toast(s) {
  const el = $("#toast"); el.textContent = s; el.classList.add("show");
  clearTimeout(toast.t); toast.t = setTimeout(() => el.classList.remove("show"), 2600);
}

// ---------------------------------------------------------------- routing
const routes = [];
const page = (pattern, needsSignIn, render) => routes.push({ re: new RegExp("^" + pattern + "$"), needsSignIn, render });
const go = h => { if (location.hash === h) route(); else location.hash = h; };
const NAV = () => [["#/dashboard", t("Dashboard")], ["#/profile", t("My Gift Profile")], ["#/occasions", t("Occasion Pages")],
  ["#/giving", t("Giving")], ["#/impact", t("Impact")], ["#/community", t("Community")], ["#/settings", t("Settings")]];

function chrome() {
  const h = location.hash || "#/";
  $("#nav").innerHTML = me() ? NAV().map(([href, label]) =>
    `<a href="${href}" class="${h.startsWith(href) ? "on" : ""}">${esc(label)}</a>`).join("") : "";
  $("#who").innerHTML = langPicker("lang-top") + " " + (me()
    ? `<span class="small muted">${esc(me().name || me().id)}</span> <button class="chip" id="out">${tx("Sign out")}</button>`
    : `<a class="btn ghost" href="#/signin">${tx("Sign in")}</a>`);
  const out = $("#out"); if (out) out.onclick = signOut;
  $("#lang-top").onchange = e => { setLang(e.target.value); saveLang(); route(); };
  $("#tagline").textContent = t("Give more meaning. Waste less.");
  $("#console-link").textContent = t("Admin console");
  document.title = "Giftwise";
}

async function route() {
  const h = (location.hash || "#/").replace(/^#/, "") || "/";
  chrome();
  const view = $("#view");
  for (const r of routes) {
    const m = h.match(r.re);
    if (!m) continue;
    if (r.needsSignIn && !me()) { sessionStorage.setItem(KEY + ":next", "#" + h); go("#/signin"); return; }
    view.innerHTML = `<div class="empty">${tx("Loading…")}</div>`;
    try { await r.render(view, ...m.slice(1).map(decodeURIComponent)); }
    catch (e) { view.innerHTML = `<div class="card"><h2>${tx("Something went wrong")}</h2><p class="err">${esc(e.message)}</p>
      <a class="btn ghost" href="#/dashboard">${tx("Back to the dashboard")}</a></div>`; }
    view.focus({ preventScroll: true }); window.scrollTo(0, 0);
    return;
  }
  view.innerHTML = `<div class="empty"><h2>${tx("Page not found")}</h2><a href="#/">${tx("Go home")}</a></div>`;
}
window.addEventListener("hashchange", route);

// ---------------------------------------------------------------- landing
page("/", false, view => {
  const start = me() ? "#/profile" : "#/signup";
  view.innerHTML = `
  <section class="hero">
    <p class="pill gold">${tx("Give more meaning. Waste less.")}</p>
    <h1>${tx("Let people give you what truly matters.")}</h1>
    <p>${tx("Share what would make you happy — a goal you're saving for, an experience, a cause, or just time together — so family and friends can give with confidence.")}</p>
    <div class="row"><a class="btn" href="${start}">${tx("Create my Gift Profile")}</a>
      <a class="btn ghost" href="#how">${tx("See how it works")}</a></div>
  </section>
  <section class="card"><h2>${tx("Most gifts don't miss by much — they just miss what the person actually needed.")}</h2>
    <div class="grid">
      <div class="stat"><b>${tx("4 in 10")}</b><span class="muted">${tx("gifts go unused within a year")}</span></div>
      <div class="stat"><b>62%</b><span class="muted">${tx("have re-gifted something they received")}</span></div>
      <div class="stat"><b>${esc(new Intl.NumberFormat(LOCALE(), { style: "currency", currency: "USD", notation: "compact", maximumFractionDigits: 0 }).format(16e9))}</b><span class="muted">${tx("spent yearly on gifts that go unwanted")}</span></div>
      <div class="stat"><b>0</b><span class="muted">${tx("of this is anyone's fault — it's a guessing problem")}</span></div>
    </div></section>
  <div class="section-title"><h2>${tx("The point isn't to give less. It's to give better.")}</h2></div>
  <div class="grid">
    <div class="card"><span class="icon">✨</span><h3>${tx("More Meaning")}</h3><p class="muted">${tx("Gifts that fit the person, not the shelf.")}</p></div>
    <div class="card"><span class="icon">🎯</span><h3>${tx("More Purpose")}</h3><p class="muted">${tx("Help with the goals people are already working toward.")}</p></div>
    <div class="card"><span class="icon">🌱</span><h3>${tx("Less Waste")}</h3><p class="muted">${tx("Fewer things nobody needed.")}</p></div>
    <div class="card"><span class="icon">💛</span><h3>${tx("Better Giving")}</h3><p class="muted">${tx("Givers know what will land, so giving feels good again.")}</p></div>
  </div>
  <div class="section-title" id="how"><h2>${tx("From profile to gift, in four steps")}</h2></div>
  <div class="grid">
    <div class="card"><b class="muted">01</b><h3>${tx("Create your profile")}</h3><p class="muted">${tx("Goals, experiences, causes, and what you'd rather not get.")}</p></div>
    <div class="card"><b class="muted">02</b><h3>${tx("Add an occasion, if you have one")}</h3><p class="muted">${tx("A birthday, a new home, a wedding, a new baby.")}</p></div>
    <div class="card"><b class="muted">03</b><h3>${tx("Share it")}</h3><p class="muted">${tx("Only with the people you choose.")}</p></div>
    <div class="card"><b class="muted">04</b><h3>${tx("They give their way")}</h3><p class="muted">${tx("Contribute, plan an experience, donate in your honor, or surprise you.")}</p></div>
  </div>
  <section class="card" style="margin-top:36px"><h2>${tx("They sent you their Giftwise page. Now what?")}</h2>
    <p>${tx("Start with the person, not the product. Your profile is free, and you're in control of what's shared and with whom.")}</p>
    <a class="btn" href="${me() ? "#/dashboard" : "#/signup"}">${tx("Create my Gift Profile")}</a></section>`;
});

// ---------------------------------------------------------------- sign-in providers (Google, Apple, Microsoft)
let providerInfo = null;
async function providersOffered() {
  providerInfo = await api("/auth/providers").catch(() => ({ sign_up: false, providers: [] }));
  return providerInfo;
}
const PROVIDER_ICON = { google: "G", apple: "", microsoft: "⊞" };
const providerButtons = info => (info.providers || []).length ? `<div class="stack">${info.providers.map(p =>
  `<button class="btn ghost sso" type="button" data-sso="${esc(p.name)}"><span aria-hidden="true">${PROVIDER_ICON[p.name] || ""}</span> ${tx("Continue with {provider}", { provider: p.title })}</button>`).join("")}
  </div><div class="or"><span>${tx("or")}</span></div>` : "";

const returnTo = () => location.origin + location.pathname;
function loadScript(src) {
  return new Promise((ok, no) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => no(new Error(t("The sign-in window couldn't load."))); document.head.appendChild(s); });
}
/** Sign in with a provider in a popup; resolves with {id_token, name}. */
async function providerSignIn(p, nonce) {
  const state = Math.random().toString(36).slice(2) + Date.now().toString(36);
  if (p.name === "apple") {
    if (!window.AppleID) await loadScript("https://appleid.cdn-apple.com/appleauth/static/jsapi/appleid/1/en_US/appleid.auth.js");
    window.AppleID.auth.init({ clientId: p.client_id, scope: "name email", redirectURI: returnTo(), state, nonce, usePopup: true });
    const r = await window.AppleID.auth.signIn();
    const n = r.user && r.user.name ? [r.user.name.firstName, r.user.name.lastName].filter(Boolean).join(" ") : null;
    return { id_token: r.authorization.id_token, name: n };
  }
  const q = new URLSearchParams({ client_id: p.client_id, redirect_uri: returnTo(), response_type: "id_token",
    scope: "openid email profile", nonce, state, prompt: "select_account", ...(p.name === "microsoft" ? { response_mode: "fragment" } : {}) });
  const w = window.open(p.authorize + "?" + q, "giftwise-sso", "width=480,height=640");
  if (!w) throw new Error(t("Allow pop-ups for this page to sign in with {provider}.", { provider: p.title }));
  return new Promise((ok, no) => {
    const timer = setInterval(() => { if (w.closed) { clearInterval(timer); window.removeEventListener("message", on); no(new Error(t("Sign-in was cancelled."))); } }, 600);
    function on(ev) {
      if (ev.origin !== location.origin || !ev.data || !ev.data.giftwiseSso || ev.data.state !== state) return;
      clearInterval(timer); window.removeEventListener("message", on);
      if (ev.data.error || !ev.data.id_token) no(new Error(ev.data.error || t("Sign-in was cancelled.")));
      else ok({ id_token: ev.data.id_token, name: null });
    }
    window.addEventListener("message", on);
  });
}
function wireProviders(view, info, onToken, errEl) {
  view.querySelectorAll("[data-sso]").forEach(b => b.onclick = async () => {
    errEl.textContent = "";
    const p = info.providers.find(x => x.name === b.dataset.sso);
    try {
      const fresh = await api("/auth/providers");   // a new nonce for each attempt
      const got = await providerSignIn(p, fresh.nonce);
      await onToken(p, got, fresh.nonce);
    } catch (e) { errEl.textContent = e.message; }
  });
}
const ssoSignIn = async (p, got, nonce) => {
  const r = await api("/auth/sso", { provider: p.name, id_token: got.id_token, nonce, name: got.name });
  if (!r.token) throw new Error(r.message || t("Sign-in failed"));
  signedIn(r);
};

// ---------------------------------------------------------------- sign in
page("/signin", false, async view => {
  const info = await providersOffered();
  view.innerHTML = `<div class="card stack" style="max-width:420px;margin:0 auto">
    <h2>${tx("Sign in to Giftwise")}</h2>
    ${providerButtons(info)}
    <form id="f" class="stack">
      <div class="field"><label for="u">${tx("Username")}</label><input id="u" autocomplete="username" required /></div>
      <div class="field"><label for="p">${tx("Password")}</label><input id="p" type="password" autocomplete="current-password" required /></div>
      <div class="err" id="e" role="alert"></div>
      <button class="btn" type="submit">${tx("Sign in")}</button>
    </form>
    ${info.sign_up ? `<p class="small">${tx("New to Giftwise?")} <a href="#/signup">${tx("Create an account")}</a></p>` : ""}</div>`;
  wireProviders(view, info, ssoSignIn, $("#e"));
  $("#f").onsubmit = async ev => {
    ev.preventDefault(); $("#e").textContent = "";
    try {
      const r = await api("/auth/password", { user: $("#u").value.trim(), password: $("#p").value });
      if (!r.token) throw new Error(r.message || t("Sign-in failed"));
      signedIn(r);
    } catch (e) { $("#e").textContent = e.message; }
  };
});

// ---------------------------------------------------------------- sign up
page("/signup", false, async view => {
  if (me()) { go("#/dashboard"); return; }
  const info = await providersOffered();
  if (!info.sign_up) {
    view.innerHTML = `<div class="card stack" style="max-width:460px;margin:0 auto"><h2>${tx("Create an account")}</h2>
      <p class="muted">${tx("Accounts here are opened by an administrator. Ask the person who invited you.")}</p>
      <a class="btn ghost" href="#/signin">${tx("Sign in")}</a></div>`;
    return;
  }
  view.innerHTML = `<div class="card stack" style="max-width:460px;margin:0 auto">
    <h2>${tx("Create your Giftwise account")}</h2>
    <p class="muted small">${tx("Free, and you decide who sees what.")}</p>
    ${providerButtons(info)}
    <form id="f" class="stack">
      <div class="field"><label for="n">${tx("Your name")}</label><input id="n" autocomplete="name" required maxlength="80" /></div>
      <div class="field"><label for="u">${tx("Username")}</label><input id="u" autocomplete="username" required pattern="[a-z][a-z0-9._-]{1,30}" />
        <div class="small muted">${tx("Lower-case letters, digits, dots or dashes; you sign in with it.")}</div></div>
      <div class="field"><label for="m">${tx("Email")}</label><input id="m" type="email" autocomplete="email" required />
        <div class="small muted">${tx("We send a code to confirm it. Only you see it.")}</div></div>
      <div class="field"><label for="p">${tx("Password")}</label><input id="p" type="password" autocomplete="new-password" required minlength="12" />
        <div class="small muted">${tx("At least 12 characters, with upper and lower case letters and a digit.")}</div></div>
      <div class="field"><label for="p2">${tx("Password again")}</label><input id="p2" type="password" autocomplete="new-password" required /></div>
      <div class="err" id="e" role="alert"></div>
      <button class="btn" type="submit">${tx("Create account")}</button>
    </form>
    <p class="small">${tx("Already have an account?")} <a href="#/signin">${tx("Sign in")}</a></p></div>`;
  wireProviders(view, info, ssoSignIn, $("#e"));
  $("#u").oninput = () => { $("#u").value = $("#u").value.toLowerCase().replace(/[^a-z0-9._-]/g, ""); };
  $("#f").onsubmit = async ev => {
    ev.preventDefault(); $("#e").textContent = "";
    if ($("#p").value !== $("#p2").value) { $("#e").textContent = t("The two passwords don't match."); return; }
    try {
      const r = await api("/auth/sign-up", { user: $("#u").value.trim(), name: $("#n").value.trim(), email: $("#m").value.trim(), password: $("#p").value });
      if (!r.signup) throw new Error(r.message || t("Sign-up failed"));
      confirmCode(view, r);
    } catch (e) { $("#e").textContent = e.message; }
  };
});

function confirmCode(view, r) {
  view.innerHTML = `<div class="card stack" style="max-width:460px;margin:0 auto">
    <h2>${tx("Check your email")}</h2>
    <p>${tx("We sent a 6-digit code to {email}. It works for {minutes} minutes.", { email: r.sent_to, minutes: r.minutes })}</p>
    ${r.demo_code ? `<div class="pill gold">${tx("Demo: no email is sent here. Your code is {code}.", { code: r.demo_code })}</div>` : ""}
    <form id="f" class="stack">
      <div class="field"><label for="c">${tx("Code")}</label><input id="c" inputmode="numeric" autocomplete="one-time-code" maxlength="6" required /></div>
      <div class="err" id="e" role="alert"></div>
      <button class="btn" type="submit">${tx("Confirm and sign in")}</button>
    </form>
    <a class="small" href="#/signup">${tx("Start again")}</a></div>`;
  $("#f").onsubmit = async ev => {
    ev.preventDefault(); $("#e").textContent = "";
    try {
      const c = await api("/auth/sign-up/confirm", { signup: r.signup, code: $("#c").value.trim() });
      if (!c.token) throw new Error(c.message || t("That code isn't right."));
      signedIn(c);
    } catch (e) { $("#e").textContent = e.message; }
  };
}

// ---------------------------------------------------------------- the model's words, in one place
const SECTIONS = {
  goals: { t: "My Goals", give: "Help a goal", d: "Things you're working toward that someone could help with.", icon: "🎯" },
  choice: { t: "Give Me Choice", give: "Give me choice", d: "Flexible options — gift cards, cash, anything open-ended.", icon: "💰" },
  experience: { t: "Experiences", give: "Give an experience", d: "Things that can be booked or arranged — by anyone, even someone far away.", icon: "🌍" },
  cause: { t: "Causes I Care About", give: "Support a cause", d: "Causes or nonprofits a giver could donate to in your honor.", icon: "❤️" },
  surprise: { t: "Surprise Me", give: "Surprise me", d: "How much freedom should givers have?", icon: "🎲" },
  time_help: { t: "Time / Help", give: "Give your time", d: "Things that only count because it's you, in person — not something that can be booked.", icon: "🤝" },
  keepsake: { t: "Keepsake", give: "Make a keepsake", d: "A physical thing to keep — a photo, something handmade, or an object tied to a memory.", icon: "📸" },
};
const ITEM_SECTIONS = ["choice", "experience", "cause", "time_help", "keepsake"];
const GIVE_VERB = { experience: "Plan this", cause: "Donate in their honor", choice: "Send a gift card or contribution",
  time_help: "Offer this", keepsake: "Make this" };
const SURPRISE = {
  guided: ["Guided", "Choose from the things I've mentioned."],
  you_decide: ["You Decide", "Pick something that fits my interests, even if it's not on my list."],
  full_trust: ["Full Trust", "I trust you completely — you still won't see anything from my avoid list."],
};
const OCC_TYPES = { birthday: "Birthday", housewarming: "New Home", wedding: "Wedding", new_baby: "New baby",
  graduation: "Graduation", holiday: "Holiday", custom: "Something else" };
const VIS = { public: "Public", shared: "Shared only", private: "Private" };
const PAGE_STATUS = { draft: "Draft", live: "Live", expired: "Expired", cancelled: "Cancelled" };
const INTENT_STATUS = { planned: "planned", given: "given", thanked: "thanked", cancelled: "cancelled" };
const PARTS = { goal: "a goal", choice: "Give Me Choice", experience: "Experiences", cause: "Causes I Care About",
  time_help: "Time / Help", keepsake: "Keepsake", about_me: "About me", surprise_level: "Surprise Me", avoid: "Please don't buy me" };
const csv = v => String(v || "").split(",").map(x => x.trim()).filter(Boolean);
const uid = () => me().id;
const myProfile = () => one("GiftProfile", { user_id: uid() });
const has = (ids, id) => csv(ids).includes(String(id));
// What a member may see of someone else's records: the same rules the app's read policies apply to members. The
// implementation consultant reads everything as an admin; on these pages they see what a member would.
const reachable = r => r.user_id === uid() || r.reach === "anyone" || (r.reach === "viewers" && has(r.viewer_ids, uid()));
const pageOpen = o => o.user_id === uid() || (o.status === "live" && String(o.expires_on) >= new Date().toISOString().slice(0, 10)
  && (o.open_by_link === true || has(o.viewer_ids, uid())));
const inCircle = a => has(a.audience_ids, uid());
const cards = {};   // user id -> their card part (name and handle), as far as I may see it
async function cardOf(id) {
  if (!(id in cards)) cards[id] = (await list("ProfilePart", { user_id: id, part: "card" })).filter(reachable)[0] || null;
  return cards[id];
}
const nameOf = async id => { const c = await cardOf(id); return c ? c.display_name : t("Someone"); };
const firstName = n => String(n || "").split(" ")[0];
const ofTarget = g => t("{raised} of {target}", { raised: money(g.raised_amount, g.currency), target: money(g.target_amount, g.currency) });

async function needProfile(view) {
  const p = await myProfile();
  if (p) return p;
  view.innerHTML = `<div class="card" style="max-width:560px">
    <h2>${tx("Create your Gift Profile")}</h2>
    <p class="muted">${tx("This is you, all year round. People you share it with see what would make you happy.")}</p>
    <div id="confirm-host"></div>
    <div class="field"><label for="dn">${tx("Your name, as people see it")}</label><input id="dn" value="${esc(me().name || "")}" /></div>
    <div class="field"><label for="hd">${tx("Your link name")}</label><input id="hd" placeholder="${tx("e.g. raj")}" />
      <div class="small muted">${tx("Your profile link:")} giftwise/<span id="hdv">…</span></div></div>
    <div class="row" style="margin-top:16px"><button class="btn" id="mk">${tx("Create my Gift Profile")}</button></div></div>`;
  $("#hd").oninput = () => { $("#hd").value = $("#hd").value.toLowerCase().replace(/[^a-z0-9-]/g, ""); $("#hdv").textContent = $("#hd").value || "…"; };
  $("#mk").onclick = async () => {
    const r = await act("create_gift_profile", { display_name: $("#dn").value.trim(), handle: $("#hd").value.trim(), currency: "USD" },
      t("Create your Gift Profile?"), { confirmLabel: t("Create it") });
    if (r) route();
  };
  return null;
}

// ---------------------------------------------------------------- dashboard
page("/dashboard", true, async view => {
  const p = await needProfile(view); if (!p) return;
  const [goals, items, pages, acts] = await Promise.all([
    list("GivingGoal", { user_id: uid() }), list("ProfileItem", { user_id: uid() }),
    list("Occasion", { user_id: uid() }), list("Activity")]);
  const liveGoals = goals.filter(g => g.status === "active");
  const its = items.filter(i => i.status !== "removed");
  const missing = csv(p.missing_parts);
  const openPages = pages.filter(o => ["draft", "live"].includes(o.status)), closed = pages.filter(o => !["draft", "live"].includes(o.status));
  const mine = acts.filter(inCircle)
    .sort((a, b) => String(b.created_on).localeCompare(String(a.created_on))).slice(0, 6);
  const tile = s => {
    const shown = its.filter(i => i.section === s && i.visible !== false);
    return `<a class="card" href="#/profile" style="color:inherit"><span class="icon">${SECTIONS[s].icon}</span><h3>${tx(SECTIONS[s].t)}</h3>
      ${shown.length ? `<div class="small muted">${shown.slice(0, 3).map(i => esc(i.label)).join(", ")}</div>`
        : `<div class="small muted">${tx("Not shown on your profile")}</div><span class="small">${tx("Turn on →")}</span>`}</a>`;
  };
  view.innerHTML = `
    <h1>${tx("Welcome back, {name}", { name: firstName(p.display_name) || me().name })}</h1>
    <p class="muted">${tx("Here's what's happening with your profile and gift pages.")}</p>
    <div class="card stack">
      <div class="row spread"><div><h2 style="margin:0">${tx("My Gift Profile")}</h2><span class="small muted">${tx("always on, year-round")}</span></div>
        <a href="#/profile">${tx("Edit profile →")}</a></div>
      <div><div class="row spread small"><b>${tx("Profile completeness")}</b><span>${tx("{n}% complete", { n: p.completion_percentage || 0 })}${missing.length ? " · " + esc(tn("{n} section left", "{n} sections left", missing.length)) : ""}</span></div>
        <div class="bar"><i style="width:${p.completion_percentage || 0}%"></i></div></div>
      ${missing.length ? `<ul class="list">${missing.slice(0, 4).map(m => `<li><span>${tx("Add {part}", { part: t(PARTS[m] || m.replace(/_/g, " ")) })}</span><a href="#/profile">${tx("Add →")}</a></li>`).join("")}</ul>` : ""}
    </div>
    <div class="section-title"><h2>${tx("Goals")}</h2><a href="#/profile">${tx("+ Add goal")}</a></div>
    <div class="grid">${liveGoals.map(g => `<a class="card" href="#/profile" style="color:inherit"><span class="icon">🎯</span><h3>${esc(g.label)}</h3>
      <div class="small muted">${esc(ofTarget(g))}</div>
      <div class="bar" style="margin-top:8px"><i style="width:${pct(g.raised_amount, g.target_amount)}%"></i></div></a>`).join("")
      || `<div class="card empty">${tx("No goals yet.")} <a href="#/profile">${tx("Add one people could help with.")}</a></div>`}</div>
    <div class="section-title"><h2>${tx("What's on your profile")}</h2></div>
    <div class="grid">${ITEM_SECTIONS.map(tile).join("")}
      <a class="card" href="#/profile" style="color:inherit"><span class="icon">🎲</span><h3>${tx("Surprise Me")}</h3>
        <div class="small muted">${p.surprise_level ? tx("Level: {level}", { level: t(SURPRISE[p.surprise_level][0]) }) : tx("Not set")}${csv(p.surprise_hints).length ? " · " + tx("hints: {hints}", { hints: csv(p.surprise_hints).join(", ") }) : ""}</div></a></div>
    <div class="section-title"><h2>${tx("Occasion Pages")} <span class="small muted">${tx("temporary, tied to an event")}</span></h2>
      <a class="btn" href="#/occasions/new">${tx("+ Create New Occasion")}</a></div>
    <div class="row small muted" style="margin-bottom:10px"><span class="pill live">${tx("Active {n}", { n: openPages.length })}</span><span class="pill">${tx("Closed {n}", { n: closed.length })}</span></div>
    <div class="grid">${pages.sort((a, b) => String(b.expires_on).localeCompare(String(a.expires_on))).map(o => `
      <a class="card" href="#/occasions/${esc(o.occasion_id)}" style="color:inherit"><h3>${esc(o.title)}</h3>
        <div class="row spread small"><span class="muted">${o.status === "live" ? tx("Expires {date}", { date: day(o.expires_on) }) : o.status === "draft" ? tx("Draft") : tx("Ended {date}", { date: day(o.expires_on) })}</span>
        <span class="pill ${o.status === "live" ? "live" : ""}">${o.status === "live" ? tx("Live →") : tx(PAGE_STATUS[o.status] || o.status)}</span></div></a>`).join("")
      || `<div class="card empty">${tx("No occasion pages yet.")}</div>`}</div>
    <div class="section-title"><h2>${tx("Recent activity")}</h2><a href="#/community">${tx("See all →")}</a></div>
    <div class="card">${mine.length ? `<ul class="list">${mine.map(a => `<li><span>${esc(a.text)}</span><span class="small muted">${esc(ago(a.created_on))}</span></li>`).join("")}</ul>`
      : `<div class="empty">${tx("Nothing yet. Share your profile and activity shows up here.")}</div>`}</div>`;
});

// ---------------------------------------------------------------- my gift profile (editor)
page("/profile", true, async view => {
  const p = await needProfile(view); if (!p) return;
  const [goals, items, charities] = await Promise.all([
    list("GivingGoal", { user_id: uid() }), list("ProfileItem", { user_id: uid() }), list("Charity")]);
  const checking = charities.filter(c => c.registry_status === "checking");
  const its = items.filter(i => i.status !== "removed");
  const save = async (input, what) => { if (await act("update_gift_profile", { profile_id: p.profile_id, ...input }, what)) route(); };
  const itemList = s => its.filter(i => i.section === s).map(i => `<li><span>${esc(i.label)}${i.visible === false ? ` <span class="pill">${tx("hidden")}</span>` : ""}</span>
      <span class="row"><button class="chip" data-vis="${esc(i.item_id)}" data-v="${i.visible === false ? "1" : "0"}">${i.visible === false ? tx("Show") : tx("Hide")}</button>
      <button class="x" title="${tx("Remove")}" data-rm="${esc(i.item_id)}" data-l="${esc(i.label)}">×</button></span></li>`).join("");
  view.innerHTML = `
    <h1>${tx("My Gift Profile")}</h1>
    <p class="muted">${tx("This is you, all year round, as people see it at giftwise/{handle}. Update sections with what you love and choose what's visible. Your Occasion Pages draw from it.", { handle: p.handle })}</p>
    <div class="row"><a class="btn ghost" href="#/p/${esc(p.handle)}">${tx("Preview profile")}</a></div>
    <div id="confirm-host" style="margin-top:16px"></div>
    <div class="stack" style="margin-top:16px">
      <section class="card stack"><div class="row spread"><h2 style="margin:0">🎯 ${tx("My Goals")}</h2></div>
        <p class="muted">${tx(SECTIONS.goals.d)}</p>
        <ul class="list">${goals.filter(g => g.status === "active").map(g => `<li><span>${esc(g.label)} <span class="small muted">${esc(ofTarget(g))}</span></span>
          <button class="x" title="${tx("Close this goal")}" data-close="${esc(g.goal_id)}" data-l="${esc(g.label)}">×</button></li>`).join("") || `<li class="muted">${tx("No goals yet.")}</li>`}</ul>
        <div class="row"><input id="gl" placeholder="${tx("A goal, e.g. Japan trip")}" style="flex:2" /><input id="gt" type="number" min="1" placeholder="${tx("Target amount")}" style="flex:1" />
          <button class="btn ghost" id="ga">${tx("+ Add goal")}</button></div></section>
      ${ITEM_SECTIONS.map(s => `<section class="card stack"><h2 style="margin:0">${SECTIONS[s].icon} ${tx(SECTIONS[s].t)}</h2><p class="muted">${tx(SECTIONS[s].d)}</p>
        <ul class="list">${itemList(s) || `<li class="muted">${tx("Nothing here yet.")}</li>`}</ul>
        <div class="row">${s === "cause"
          ? `<select id="add-${s}" style="flex:1"><option value="">${tx("Choose a verified charity…")}</option>${charities.filter(c => c.verified_501c3 === true)
              .map(c => `<option value="${esc(c.charity_id)}">${esc(c.name)}</option>`).join("")}</select>`
          : `<input id="add-${s}" placeholder="${tx("Add to {section}", { section: t(SECTIONS[s].t) })}" style="flex:1" />`}
          <button class="btn ghost" data-add="${s}">${tx("+ Add")}</button></div>
        ${s === "cause" ? `<details><summary class="small">${tx("Not listed? Have it checked against the charity registry")}</summary>
          <div class="row" style="margin-top:8px"><input id="cn" placeholder="${tx("Charity name")}" style="flex:2" /><input id="ce" placeholder="${tx("EIN, e.g. 23-7245152")}" style="flex:1" />
          <button class="btn ghost" id="cc">${tx("Check it")}</button></div>
          <div class="small muted">${tx("Only registered 501(c)(3) charities can be added. A check takes a moment; it appears in the list when verified.")}</div></details>
          ${checking.length ? `<div class="small muted">${tx("Being checked: {names}", { names: checking.map(c => c.name).join(", ") })}</div>` : ""}` : ""}</section>`).join("")}
      <section class="card stack"><h2 style="margin:0">🎲 ${tx("Surprise Me")}</h2><p class="muted">${tx(SECTIONS.surprise.d)}</p>
        ${Object.entries(SURPRISE).map(([k, [lv, d]]) => `<label class="row" style="font-weight:400"><input type="radio" name="sl" value="${k}" style="width:auto" ${p.surprise_level === k ? "checked" : ""}/> <span><b>${tx(lv)}</b> — <span class="muted">${tx(d)}</span></span></label>`).join("")}
        <div class="field"><label for="sh">${tx("Surprise me with")}</label><input id="sh" value="${esc(p.surprise_hints || "")}" placeholder="${tx("e.g. food, travel-related")}" /></div>
        <div class="row"><button class="btn ghost" id="ss">${tx("Save surprise settings")}</button></div></section>
      <section class="card stack"><h2 style="margin:0">🚫 ${tx("Please don't buy me")}</h2><p class="muted">${tx("Categories you'd rather not receive — applies across your whole profile.")}</p>
        <div class="field"><input id="av" value="${esc(p.avoid || "")}" placeholder="${tx("e.g. clothing, home décor, kitchen gadgets")}" /></div>
        <div class="row"><button class="btn ghost" id="sa">${tx("Save list")}</button></div></section>
      <section class="card stack"><h2 style="margin:0">${tx("About me")}</h2>
        <textarea id="ab" placeholder="${tx("A few lines about you")}">${esc(p.about_me || "")}</textarea>
        <div class="row"><button class="btn ghost" id="sb">${tx("Save")}</button></div></section>
    </div>`;
  $("#ga").onclick = async () => {
    const label = $("#gl").value.trim(), n = Number($("#gt").value);
    if (!label || !(n > 0)) return toast(t("Give the goal a name and a target amount."));
    if (await act("set_giving_goal", { label, target_amount: n, currency: p.currency || "USD" }, t("Add the goal “{label}” ({amount})?", { label, amount: money(n, p.currency) }))) route();
  };
  view.querySelectorAll("[data-close]").forEach(b => b.onclick = async () => {
    if (await act("close_goal", { goal_id: Number(b.dataset.close) }, t("Close the goal “{label}”? People can no longer contribute to it.", { label: b.dataset.l }), { confirmLabel: t("Close goal") })) route();
  });
  view.querySelectorAll("[data-add]").forEach(b => b.onclick = async () => {
    const s = b.dataset.add, el = $("#add-" + s), v = el.value.trim();
    if (!v) return;
    const input = s === "cause" ? { section: s, charity_id: Number(v), label: el.options[el.selectedIndex].text, visible: true } : { section: s, label: v, visible: true };
    if (await act("add_profile_item", input, t("Add “{label}” to {section}?", { label: input.label, section: t(SECTIONS[s].t) }))) route();
  });
  view.querySelectorAll("[data-rm]").forEach(b => b.onclick = async () => {
    if (await act("remove_profile_item", { item_id: Number(b.dataset.rm) }, t("Remove “{label}” from your profile?", { label: b.dataset.l }), { confirmLabel: t("Remove") })) route();
  });
  view.querySelectorAll("[data-vis]").forEach(b => b.onclick = async () => {
    const show = b.dataset.v === "1";
    if (await act(show ? "show_profile_item" : "hide_profile_item", { item_id: Number(b.dataset.vis) }, show ? t("Show this on your profile?") : t("Hide this from your profile?"))) route();
  });
  if ($("#cc")) $("#cc").onclick = async () => {
    const name = $("#cn").value.trim(), ein = $("#ce").value.trim();
    if (!name || !ein) return toast(t("Give the charity's name and its EIN."));
    if (await act("request_charity_check", { name, ein }, t("Check “{name}” (EIN {ein}) with the charity registry?", { name, ein }), { confirmLabel: t("Check it") })) route();
  };
  $("#ss").onclick = () => { const sl = view.querySelector("[name=sl]:checked"); save({ surprise_level: sl ? sl.value : null, surprise_hints: $("#sh").value.trim() }, t("Save your Surprise Me settings?")); };
  $("#sa").onclick = () => save({ avoid: $("#av").value.trim() }, t("Save your “Please don't buy me” list?"));
  $("#sb").onclick = () => save({ about_me: $("#ab").value.trim() }, t("Save your About me?"));
});

// ---------------------------------------------------------------- occasion pages (owner)
page("/occasions", true, async view => {
  const p = await needProfile(view); if (!p) return;
  const pages = await list("Occasion", { user_id: uid() });
  view.innerHTML = `<div class="row spread"><h1>${tx("Occasion Pages")}</h1><a class="btn" href="#/occasions/new">${tx("+ Create New Occasion")}</a></div>
    <p class="muted">${tx("Temporary pages tied to an event. Each shows only the parts of your profile you choose.")}</p>
    <div class="grid">${pages.map(o => `<a class="card" href="#/occasions/${esc(o.occasion_id)}" style="color:inherit"><h3>${esc(o.title)}</h3>
      <div class="small muted">${esc(label("Occasion", "occasion_type", o.occasion_type, OCC_TYPES[o.occasion_type]))} · ${o.status === "live" ? tx("Expires {date}", { date: day(o.expires_on) }) : esc(label("Occasion", "status", o.status, PAGE_STATUS[o.status]))}</div></a>`).join("")
      || `<div class="card empty">${tx("No occasion pages yet.")}</div>`}</div>`;
});

function occasionForm(o, goals) {
  const secs = csv(o && o.sections);
  return `<div class="field"><label for="ot">${tx("Title")}</label><input id="ot" value="${esc(o ? o.title : "")}" placeholder="${tx("e.g. Raj's 30th Birthday")}" /></div>
    ${o ? "" : `<div class="field"><label for="ty">${tx("Occasion")}</label><select id="ty">${Object.entries(OCC_TYPES).map(([k, v]) => `<option value="${k}">${tx(v)}</option>`).join("")}</select></div>`}
    <div class="field"><label for="om">${tx("A note at the top")}</label><textarea id="om" placeholder="${tx("What would make you happiest this time?")}">${esc(o ? o.message : "")}</textarea></div>
    <div class="field"><label for="oe">${tx("Expires on")}</label><input id="oe" type="date" value="${esc(o && o.expires_on ? String(o.expires_on).slice(0, 10) : "")}" /></div>
    <div class="field"><label>${tx("Show these parts of my profile")}</label><div class="row">${Object.keys(SECTIONS).map(s => `<label class="chip ${!o || secs.includes(s) ? "on" : ""}" style="font-weight:500">
      <input type="checkbox" data-sec="${s}" ${!o || secs.includes(s) ? "checked" : ""} style="display:none" />${SECTIONS[s].icon} ${tx(SECTIONS[s].t)}</label>`).join("")}</div></div>
    <div class="field"><label for="og">${tx("Feature a goal")}</label><select id="og"><option value="">${tx("None")}</option>${goals.filter(g => g.status === "active")
      .map(g => `<option value="${esc(g.goal_id)}" ${o && String(o.goal_id) === String(g.goal_id) ? "selected" : ""}>${esc(g.label)}</option>`).join("")}</select></div>
    <div class="field"><label for="oa">${tx("Please don't buy me (this page only; empty: your profile's list)")}</label><input id="oa" value="${esc(o ? o.avoid || "" : "")}" /></div>
    ${translationFields(o, [["title", "Title"], ["message", "A note at the top", true]])}`;
}
function wireChips(view) {
  view.querySelectorAll("[data-sec]").forEach(c => c.onchange = () => c.parentElement.classList.toggle("on", c.checked));
}
const formSections = view => [...view.querySelectorAll("[data-sec]:checked")].map(c => c.dataset.sec).join(",");

page("/occasions/new", true, async view => {
  const p = await needProfile(view); if (!p) return;
  const goals = await list("GivingGoal", { user_id: uid() });
  view.innerHTML = `<h1>${tx("Create an Occasion Page")}</h1><div id="confirm-host"></div><div class="card stack" style="max-width:680px">${occasionForm(null, goals)}
    <div class="row"><button class="btn" id="mk">${tx("Create page")}</button><a class="btn ghost" href="#/occasions">${tx("Cancel")}</a></div></div>`;
  wireChips(view);
  $("#mk").onclick = async () => {
    const input = { title: $("#ot").value.trim(), occasion_type: $("#ty").value, message: $("#om").value.trim(),
      expires_on: $("#oe").value, sections: formSections(view), goal_id: $("#og").value ? Number($("#og").value) : null, avoid: $("#oa").value.trim() || null,
      _i18n: translationsIn(view) };
    if (!input.title || !input.expires_on) return toast(t("Give the page a title and an end date."));
    const r = await act("create_occasion", input, t("Create “{title}” as a draft? It isn't visible to anyone until you publish it.", { title: input.title }), { confirmLabel: t("Create draft") });
    if (r) go("#/occasions");
  };
});

page("/occasions/([^/]+)", true, async (view, rid) => {
  const id = Number(rid);
  const p = await needProfile(view); if (!p) return;
  const [o, goals, shares] = await Promise.all([one("Occasion", { occasion_id: id, user_id: uid() }, { edit: true }),
    list("GivingGoal", { user_id: uid() }), list("Share", { owner_id: uid() })]);
  if (!o) { view.innerHTML = `<div class="empty">${tx("That page isn't yours, or no longer exists.")}</div>`; return; }
  const mineShares = shares.filter(s => s.status === "active" && (!s.occasion_id || s.occasion_id === o.occasion_id));
  const editable = ["draft", "live"].includes(o.status);
  view.innerHTML = `<div class="row spread"><h1>${esc(o.title)}</h1><span class="pill ${o.status === "live" ? "live" : ""}">${esc(label("Occasion", "status", o.status, PAGE_STATUS[o.status]))}</span></div>
    <p class="muted">${o.status === "live" ? tx("Live · expires {date}", { date: day(o.expires_on) }) : o.status === "draft" ? tx("Draft — only you can see it") : tx("This page is closed.")}</p>
    <div class="row"><a class="btn ghost" href="#/p/${esc(p.handle)}/${esc(o.occasion_id)}">${tx("Preview page")}</a>
      ${o.status === "draft" ? `<button class="btn" id="pub">${tx("Publish")}</button>` : ""}
      ${editable ? `<button class="btn ghost" id="can">${tx("Cancel this page")}</button>` : ""}</div>
    <div id="confirm-host" style="margin-top:16px"></div>
    ${editable ? `<div class="card stack" style="margin-top:16px">${occasionForm(o, goals)}<div class="row"><button class="btn ghost" id="sv">${tx("Save changes")}</button></div></div>` : ""}
    <div class="card stack" style="margin-top:16px"><h2 style="margin:0">${tx("Shared with")}</h2>
      <p class="small muted">${tx("Only the people you share with can see this page (and anyone with your link, if your profile is findable by link).")}</p>
      <ul class="list">${mineShares.map(s => `<li><span>${esc(s.shared_with)}${s.occasion_id ? "" : ` <span class="small muted">${tx("(whole profile)")}</span>`}</span>
        <button class="x" data-rs="${esc(s.share_id)}" data-w="${esc(s.shared_with)}" title="${tx("Stop sharing")}">×</button></li>`).join("") || `<li class="muted">${tx("Nobody yet.")}</li>`}</ul>
      ${editable ? `<div class="row"><input id="sw" placeholder="${tx("Their Giftwise link name, e.g. mia")}" style="flex:1" /><button class="btn ghost" id="sh">${tx("Share")}</button></div>` : ""}</div>`;
  wireChips(view);
  if ($("#pub")) $("#pub").onclick = async () => { if (await act("publish_occasion", { occasion_id: id }, t("Publish “{title}”? The people it's shared with will see it.", { title: o.title }), { confirmLabel: t("Publish") })) route(); };
  if ($("#can")) $("#can").onclick = async () => { if (await act("cancel_occasion", { occasion_id: id }, t("Cancel “{title}”? Nobody can give through it after this.", { title: o.title }), { confirmLabel: t("Cancel the page") })) route(); };
  if ($("#sv")) $("#sv").onclick = async () => {
    const input = { occasion_id: id, title: $("#ot").value.trim(), message: $("#om").value.trim(), expires_on: $("#oe").value,
      sections: formSections(view), goal_id: $("#og").value ? Number($("#og").value) : null, avoid: $("#oa").value.trim() || null,
      _i18n: translationsIn(view) };
    if (await act("update_occasion", input, t("Save changes to “{title}”?", { title: input.title }))) route();
  };
  if ($("#sh")) $("#sh").onclick = async () => {
    const w = $("#sw").value.trim(); if (!w) return;
    if (await act("share_with", { handle: w.toLowerCase(), occasion_id: id }, t("Share “{title}” with {who}? They'll be able to see it and give through it.", { title: o.title, who: w }), { confirmLabel: t("Share") })) route();
  };
  view.querySelectorAll("[data-rs]").forEach(b => b.onclick = async () => {
    if (await act("remove_share", { share_id: Number(b.dataset.rs) }, t("Stop sharing with {who}?", { who: b.dataset.w }), { confirmLabel: t("Stop sharing") })) route();
  });
});

// ---------------------------------------------------------------- someone's profile or page, and the ways to give
// A profile is read through its parts (card, about, preferences), its items and its goals, each with its own reach:
// what the person shared with me, or made public. An occasion page shows only the parts it names.
async function profileOf(handle) {
  const parts = (await list("ProfilePart", { handle })).filter(reachable);
  const card = parts.find(x => x.part === "card");
  if (!card) return null;
  const owner = card.user_id;
  const [items, goals, pages] = await Promise.all([list("ProfileItem", { user_id: owner }),
    list("GivingGoal", { user_id: owner }), list("Occasion", { user_id: owner })]);
  return { owner, card, about: parts.find(x => x.part === "about"), prefs: parts.find(x => x.part === "preferences"),
    items: items.filter(i => i.status !== "removed" && i.visible !== false && reachable(i)),
    goals: goals.filter(g => g.status === "active" && reachable(g)), pages: pages.filter(pageOpen) };
}

async function renderGiving(view, handle, occasionId) {
  const pr = await profileOf(handle);
  const o = pr && occasionId ? pr.pages.find(x => String(x.occasion_id) === String(occasionId)) : null;
  if (!pr || (occasionId && !o)) {
    view.innerHTML = `<div class="card empty"><h2>${tx("This page isn't available")}</h2>
      <p>${tx("It may not be shared with you, it may have ended, or the link may be wrong.")}</p><a href="#/giving">${tx("See who has shared with you →")}</a></div>`;
    return;
  }
  const own = pr.owner === uid();
  if (o && !own) api("/actions/view_page", { input: { occasion_id: o.occasion_id } }).catch(() => null);   // shows in their activity
  const secs = o ? csv(o.sections) : Object.keys(SECTIONS);
  const shows = s => secs.includes(s);
  const name = firstName(pr.card.display_name) || handle;
  const goals = pr.goals.filter(g => !o || !o.goal_id || String(g.goal_id) === String(o.goal_id));
  const prefs = pr.prefs || {};
  const avoid = o ? csv(o.avoid_shown || o.avoid || prefs.avoid) : csv(prefs.avoid);
  const section = s => {
    const xs = pr.items.filter(i => i.section === s);
    if (!shows(s) || !xs.length) return "";
    return `<section class="card stack"><h2 style="margin:0">${SECTIONS[s].icon} ${tx(SECTIONS[s].give)}</h2>
      <ul class="list">${xs.map(i => `<li><span>${esc(i.label)}</span>${own ? "" : `<span class="row">
        ${s === "choice" ? `<button class="btn" data-card="${esc(i.item_id)}">${tx("Send a gift card")}</button>` : ""}
        <button class="btn ghost" data-plan="${esc(i.item_id)}" data-k="${s}" data-l="${esc(i.label)}">${s === "choice" ? tx("Plan it another way") : tx(GIVE_VERB[s])}</button></span>`}</li>`).join("")}</ul></section>`;
  };
  view.innerHTML = `
    ${own ? `<div class="pill gold" style="margin-bottom:14px">${tx("Preview — what the people you share with see.")}</div>` : ""}
    <h1>${o ? esc(o.title) : tx("Ways to give to {name}", { name })}</h1>
    <p class="muted">${o ? tx("Shared by {name} · Expires {date}", { name, date: day(o.expires_on) }) : tx("Everything {name} has shared with you — pick whichever way feels right.", { name })}</p>
    ${o && o.message ? `<p class="quote">“${esc(o.message)}”</p>` : ""}
    ${!o && pr.about && pr.about.about_me ? `<p>${esc(pr.about.about_me)}</p>` : ""}
    <div id="confirm-host"></div><div id="card-host"></div>
    <div class="stack">
      ${shows("goals") && goals.length ? `<section class="card stack"><h2 style="margin:0">🎯 ${tx("Help a goal")}</h2>
        <ul class="list">${goals.map(g => `<li><span><b>${esc(g.label)}</b><br><span class="small muted">${tx("{raised} of {target} raised", { raised: money(g.raised_amount, g.currency), target: money(g.target_amount, g.currency) })}</span>
          <div class="bar" style="width:220px;margin-top:6px"><i style="width:${pct(g.raised_amount, g.target_amount)}%"></i></div></span>
          ${own ? "" : `<a class="btn" href="#/contribute/${esc(g.goal_id)}">${tx("Contribute")}</a>`}</li>`).join("")}</ul></section>` : ""}
      ${ITEM_SECTIONS.map(section).join("")}
      ${shows("surprise") && prefs.surprise_level ? `<section class="card stack"><h2 style="margin:0">🎲 ${tx("Surprise me")}</h2>
        <div><b>${tx("Level: {level}", { level: t(SURPRISE[prefs.surprise_level][0]) })}</b> <span class="muted">— ${tx(SURPRISE[prefs.surprise_level][1])}</span></div>
        ${csv(prefs.surprise_hints).length ? `<div class="small">${tx("Surprise {name} with: {hints}", { name, hints: csv(prefs.surprise_hints).join(", ") })}</div>` : ""}
        ${own ? "" : `<div class="field"><label for="sn">${tx("Your idea (only you see this)")}</label><input id="sn" placeholder="${tx("What you're planning")}" /></div>
          <div class="row"><button class="btn" id="sur">${tx("I'll surprise {name}", { name })}</button></div>`}</section>` : ""}
      ${avoid.length ? `<section class="card"><h3>🚫 ${tx("Please don't buy me")}</h3><p class="muted">${esc(avoid.join(", "))}</p></section>` : ""}
      ${!o && pr.pages.length ? `<section class="card stack"><h2 style="margin:0">${tx("Occasion pages")}</h2>${pr.pages.map(x =>
        `<a href="#/p/${esc(handle)}/${esc(x.occasion_id)}">${esc(x.title)}</a>`).join("<br>")}</section>` : ""}
    </div>`;
  const occ = o ? o.occasion_id : null;
  view.querySelectorAll("[data-plan]").forEach(b => b.onclick = async () => {
    const r = await act("plan_gift", { recipient_id: pr.owner, occasion_id: occ, kind: b.dataset.k, item_id: Number(b.dataset.plan) },
      t("{verb}: “{label}” for {name}? {name} will see that you're planning it.", { verb: t(GIVE_VERB[b.dataset.k]), label: b.dataset.l, name }), { confirmLabel: t("Yes, plan it") });
    if (r) toast(t("Planned — {name} will see it's on the way.", { name }));
  });
  view.querySelectorAll("[data-card]").forEach(b => b.onclick = () => giftCardForm($("#card-host"), pr.owner, name, occ));
  const sur = $("#sur");
  if (sur) sur.onclick = async () => {
    const r = await act("plan_gift", { recipient_id: pr.owner, occasion_id: occ, kind: "surprise", note: $("#sn").value.trim() || null },
      t("Plan a surprise for {name}? {name} won't be told what it is, just that a surprise is coming.", { name }), { confirmLabel: t("Plan the surprise") });
    if (r) toast(t("Got it — {name} won't see what you're planning, just that a surprise is coming.", { name }));
  };
}
page("/p/([^/]+)", true, (view, h) => renderGiving(view, h, null));
page("/p/([^/]+)/([^/]+)", true, (view, h, o) => renderGiving(view, h, o));

// A gift card: the giver picks a brand the issuer offers and an amount within its limits; it is paid, then issued to
// the recipient, who alone sees the redeem link.
async function giftCardForm(host, recipient, name, occasionId) {
  const brands = (await list("GiftCardBrand")).filter(b => b.active !== false);
  host.innerHTML = `<div class="card stack"><h2 style="margin:0">💳 ${tx("Send {name} a gift card", { name })}</h2>
    <div class="field"><label for="gb">${tx("Card")}</label><select id="gb">${brands.map(b => `<option value="${esc(b.brand_id)}">${esc(b.name)} (${esc(money(b.min_amount, b.currency))}–${esc(money(b.max_amount, b.currency))})</option>`).join("")}</select></div>
    <div class="field"><label for="ga">${tx("Amount")}</label><input id="ga" type="number" min="1" value="50" /></div>
    <div class="field"><label for="gn">${tx("A note (optional)")}</label><input id="gn" placeholder="${tx("Happy birthday!")}" /></div>
    <div class="row"><button class="btn" id="gs">${tx("Send gift card")}</button><button class="btn ghost" id="gx">${tx("Close")}</button></div>
    <div class="small muted">${tx("You pay now; the card is emailed to {name}. Giftwise never stores card or bank details.", { name })}</div></div>`;
  host.scrollIntoView({ block: "nearest" });
  $("#gx").onclick = () => { host.innerHTML = ""; };
  $("#gs").onclick = async () => {
    const b = brands.find(x => String(x.brand_id) === $("#gb").value), amount = Number($("#ga").value);
    if (!b) return toast(t("Choose a card."));
    if (!(amount >= Number(b.min_amount || 1)) || (b.max_amount && amount > Number(b.max_amount)))
      return toast(t("{card} takes {min} to {max}.", { card: b.name, min: money(b.min_amount, b.currency), max: money(b.max_amount, b.currency) }));
    const r = await act("send_gift_card", { recipient_id: recipient, brand_id: b.brand_id, amount, currency: b.currency || "USD",
      note: $("#gn").value.trim() || null, occasion_id: occasionId }, t("Send {name} a {amount} {card}? You'll be charged now.", { name, amount: money(amount, b.currency), card: b.name }),
      { confirmLabel: t("Pay {amount}", { amount: money(amount, b.currency) }) });
    if (r) { host.innerHTML = ""; toast(t("On its way — {name} gets it by email once it's paid and issued.", { name })); }
  };
}

page("/contribute/([^/]+)", true, async (view, gid) => {
  const g = (await list("GivingGoal", { goal_id: Number(gid) })).filter(x => x.status === "active" && reachable(x))[0];
  if (!g) { view.innerHTML = `<div class="card empty">${tx("This goal isn't available to you.")}</div>`; return; }
  if (g.user_id === uid()) { view.innerHTML = `<div class="card empty">${tx("This is your own goal — the people you share it with can contribute.")}</div>`; return; }
  const name = firstName(await nameOf(g.user_id));
  const cur = g.currency || "USD";
  let amount = 50;
  view.innerHTML = `<div class="card stack" style="max-width:560px;margin:0 auto">
    <a class="small" href="javascript:history.back()">${tx("← Back to all ways to give")}</a>
    <h1>${tx("Contribute to {name}'s {goal}", { name, goal: g.label })}</h1>
    <div><b>${tx("{amount} raised", { amount: money(g.raised_amount, cur) })}</b> <span class="muted">· ${tx("Goal: {amount}", { amount: money(g.target_amount, cur) })}</span>
      <div class="bar" style="margin-top:8px"><i style="width:${pct(g.raised_amount, g.target_amount)}%"></i></div>
      <div class="small muted" style="margin-top:6px">${esc(tn("{n} person has contributed so far", "{n} people have contributed so far", g.contributors_count || 0))} · ${tx("Any amount helps")}</div></div>
    <div class="row">${[25, 50, 100, 250].map(a => `<button class="chip ${a === amount ? "on" : ""}" data-a="${a}">${esc(money(a, cur))}</button>`).join("")}
      <input id="other" type="number" min="1" placeholder="${tx("Other")}" style="width:110px" /></div>
    <div class="field"><label for="msg">${tx("A note (optional)")}</label><input id="msg" placeholder="${tx("Hope this gets you one step closer")}" /></div>
    <div id="confirm-host"></div>
    <button class="btn" id="go">${tx("Contribute {amount}", { amount: money(amount, cur) })}</button>
    <div class="small muted">${tx("You pay now; it counts toward the goal once the payment goes through. Giftwise doesn't take a cut, and never stores card or bank details.")}</div></div>`;
  const setA = a => { amount = a; $("#go").textContent = t("Contribute {amount}", { amount: money(a, cur) }); view.querySelectorAll("[data-a]").forEach(c => c.classList.toggle("on", Number(c.dataset.a) === a)); };
  view.querySelectorAll("[data-a]").forEach(c => c.onclick = () => { $("#other").value = ""; setA(Number(c.dataset.a)); });
  $("#other").oninput = () => { const a = Number($("#other").value); if (a > 0) setA(a); };
  $("#go").onclick = async () => {
    const r = await act("contribute_to_goal", { goal_id: g.goal_id, amount, currency: cur, message: $("#msg").value.trim() || null },
      t("Contribute {amount} to {name}'s {goal}? You'll be charged now.", { amount: money(amount, cur), name, goal: g.label }), { confirmLabel: t("Pay {amount}", { amount: money(amount, cur) }) });
    if (r) { toast(t("Thank you — {name} will be told once your payment goes through.", { name })); go("#/giving"); }
  };
});

// ---------------------------------------------------------------- giving: who shared with me, and what I've given
const PAY = { pending: "payment pending", paid: "paid", failed: "payment failed", refunding: "being refunded", refunded: "refunded", pledged: "pledged" };
const CARD = { awaiting_payment: "awaiting payment", payment_failed: "payment failed", issuing: "being issued", issued: "sent",
  issue_failed: "couldn't be issued (refunded)", redeemed: "redeemed", cancelling: "being cancelled", cancelled: "cancelled" };
page("/giving", true, async view => {
  const [shares, intents, contribs, toMe, links] = await Promise.all([list("Share", { shared_with: uid() }),
    list("GivingIntent", { giver_id: uid() }), list("Contribution", { contributor_id: uid() }),
    list("GivingIntent", { recipient_id: uid() }), list("PersonalLink", { user_id: uid() })]);
  const owners = [...new Set(shares.filter(s => s.status === "active").map(s => s.owner_id))];
  const people = await Promise.all(owners.map(async o => {
    const card = await cardOf(o);
    const pages = (await list("Occasion", { user_id: o })).filter(pageOpen);
    return { o, card, pages };
  }));
  const names = {}; for (const i of intents) names[i.recipient_id] = names[i.recipient_id] || await nameOf(i.recipient_id);
  const cardsForMe = toMe.filter(i => i.kind === "choice" && i.card_id && (i.giver_id !== uid()));
  const redeem = id => (links.find(l => l.kind === "redeem" && String(l.intent_id) === String(id)) || {}).url;
  const what = i => i.kind === "surprise" ? t("A surprise") : i.kind === "choice" && i.brand_id
    ? t("A {amount} gift card", { amount: money(i.card_amount, i.card_currency) }) : t(SECTIONS[i.kind] ? SECTIONS[i.kind].give : i.kind);
  view.innerHTML = `<h1>${tx("Giving")}</h1><p class="muted">${tx("The people who've shared their Giftwise with you, and what you've given.")}</p>
    <div id="confirm-host"></div>
    <div class="grid">${people.map(({ o, card, pages }) => `<div class="card stack"><h3>${esc(card ? card.display_name : o)}</h3>
      ${card ? `<a href="#/p/${esc(card.handle)}">${tx("Ways to give →")}</a>` : ""}
      ${card ? pages.map(pg => `<a href="#/p/${esc(card.handle)}/${esc(pg.occasion_id)}">${esc(pg.title)}</a>`).join("<br>") : ""}</div>`).join("")
      || `<div class="card empty">${tx("Nobody has shared their Giftwise with you yet. When someone sends you their link, open it here.")}</div>`}</div>
    ${cardsForMe.length ? `<div class="section-title"><h2>${tx("Gift cards for you")}</h2></div><div class="card"><ul class="list">${cardsForMe.map(i =>
      `<li><span>${tx("{amount} from {who}", { amount: money(i.card_amount, i.card_currency), who: i.sender_name || t("someone") })}${i.note ? ` — “${esc(i.note)}”` : ""} <span class="pill">${tx(CARD[i.card_status] || i.card_status)}</span></span>
      ${redeem(i.intent_id) && i.card_status === "issued" ? `<a class="btn" href="${esc(redeem(i.intent_id))}" target="_blank" rel="noopener">${tx("Redeem")}</a>` : ""}</li>`).join("")}</ul></div>` : ""}
    <div class="section-title"><h2>${tx("What you've given")}</h2></div>
    <div class="card"><ul class="list">${[
      ...contribs.map(c => ({ at: c.created_on, html: `<span>${tx("Contributed {amount} to {goal}", { amount: money(c.amount, c.currency), goal: c.goal_label })} <span class="pill">${tx(PAY[c.status] || c.status)}</span></span><span class="small muted">${esc(ago(c.created_on))}</span>` })),
      ...intents.map(i => ({ at: i.created_on, html: `<span>${tx("{what} for {name}", { what: what(i), name: names[i.recipient_id] })}${i.note ? ` — ${esc(i.note)}` : ""}
        <span class="pill">${tx(i.brand_id ? (CARD[i.card_status] || i.status) : (INTENT_STATUS[i.status] || i.status))}</span></span>
        <span class="row">${i.status === "planned" && !i.brand_id ? `<button class="chip" data-given="${esc(i.intent_id)}">${tx("Mark as given")}</button>` : ""}
        ${i.brand_id && ["issued", "awaiting_payment", "issuing"].includes(i.card_status) ? `<button class="chip" data-cancel="${esc(i.intent_id)}">${tx("Cancel card")}</button>` : ""}
        <span class="small muted">${esc(ago(i.created_on))}</span></span>` }))]
      .sort((a, b) => String(b.at).localeCompare(String(a.at))).map(x => `<li>${x.html}</li>`).join("") || `<li class="muted">${tx("Nothing yet.")}</li>`}</ul></div>`;
  view.querySelectorAll("[data-given]").forEach(b => b.onclick = async () => {
    if (await act("mark_gift_given", { intent_id: Number(b.dataset.given) }, t("Mark this gift as given?"))) route();
  });
  view.querySelectorAll("[data-cancel]").forEach(b => b.onclick = async () => {
    if (await act("cancel_gift_card", { intent_id: Number(b.dataset.cancel) }, t("Cancel this gift card? If it hasn't been redeemed, it's cancelled and your payment refunded."), { confirmLabel: t("Cancel card") })) route();
  });
});

// ---------------------------------------------------------------- impact
page("/impact", true, async view => {
  const [sum, thanks, sent, contribsToMe, gifts] = await Promise.all([one("ImpactSummary", { user_id: uid() }), list("ThankYou", { to_id: uid() }),
    list("ThankYou", { from_id: uid() }), list("Contribution", { goal_owner_id: uid() }), list("GivingIntent", { recipient_id: uid() })]);
  const s = sum || {};
  const thanked = new Set(sent.map(x => String(x.contribution_id || x.intent_id)));
  const open = [];
  for (const c of contribsToMe.filter(c => c.status === "paid" && c.contributor_id !== uid()))
    open.push({ id: c.contribution_id, k: "contribution_id", t: t("{who} contributed {amount} to your {goal}", { who: c.contributor_name, amount: money(c.amount, c.currency), goal: c.goal_label }) });
  for (const i of gifts.filter(i => i.status === "given" && i.giver_id !== uid()))
    open.push({ id: i.intent_id, k: "intent_id", t: t("{who} gave you: {what}", { who: await nameOf(i.giver_id), what: i.kind === "surprise" ? t("a surprise") : t(SECTIONS[i.kind] ? SECTIONS[i.kind].give : "a gift") }) });
  const toThank = open.filter(x => !thanked.has(String(x.id)));
  view.innerHTML = `<h1>${tx("Your impact")}</h1><p class="muted">${tx("What giving better has meant for you. A simple look at how your gifts and contributions have landed — in plain terms, not projections.")}</p>
    <div class="grid">
      <div class="card stat"><b>${esc(tn("{n} goal", "{n} goals", s.goals_helped || 0))}</b><span class="muted">${tx("you helped someone reach")}</span></div>
      <div class="card stat"><b>${esc(tn("{n} experience", "{n} experiences", s.experiences_given || 0))}</b><span class="muted">${tx("you gave instead of things")}</span></div>
      <div class="card stat"><b>${esc(tn("{n} cause", "{n} causes", s.causes_supported || 0))}</b><span class="muted">${tx("supported in someone's honor")}</span></div>
      <div class="card stat"><b>${esc(tn("{n} thank-you", "{n} thank-yous", s.thank_yous_received || thanks.length))}</b><span class="muted">${tx("from people you gave to")}</span></div></div>
    <div class="section-title"><h2>${tx("What people told you")}</h2></div>
    <div class="stack">${thanks.map(x => `<div class="card"><p class="quote">“${esc(x.message)}”</p><div class="small muted">— ${esc(x.from_name)}, ${esc(ago(x.created_on))}</div></div>`).join("")
      || `<div class="card empty">${tx("No thank-yous yet.")}</div>`}</div>
    ${toThank.length ? `<div class="section-title"><h2>${tx("Say thank you")}</h2></div><div id="confirm-host"></div><div class="stack">${toThank.map(x => `<div class="card stack"><div>${esc(x.t)}</div>
      <div class="row"><input data-msg="${esc(x.id)}" placeholder="${tx("Your thank-you")}" style="flex:1" /><button class="btn ghost" data-ty="${esc(x.id)}" data-k="${x.k}">${tx("Send")}</button></div></div>`).join("")}</div>` : ""}
    <p class="small muted" style="margin-top:26px">${tx("Giftwise shows only what you and your recipients have actually reported — no estimated waste, carbon, or dollar-savings figures.")}</p>`;
  view.querySelectorAll("[data-ty]").forEach(b => b.onclick = async () => {
    const msg = view.querySelector(`[data-msg="${b.dataset.ty}"]`).value.trim();
    if (!msg) return toast(t("Write a few words first."));
    if (await act("send_thank_you", { [b.dataset.k]: Number(b.dataset.ty), message: msg }, t("Send this thank-you?"), { confirmLabel: t("Send") })) route();
  });
});

// ---------------------------------------------------------------- community: the circle's activity
page("/community", true, async view => {
  const rows = (await list("Activity")).filter(inCircle).sort((a, b) => String(b.created_on).localeCompare(String(a.created_on)));
  view.innerHTML = `<h1>${tx("Community")}</h1><h3 class="muted">${tx("Gifting activity from your connections")}</h3>
    <p class="muted">${tx("What's happened across goals, gift pages, and contributions among people you're already connected to. This only shows activity between you and people you've shared a profile or gift page with — not a public feed, and not a place to discover new people.")}</p>
    <div class="card">${rows.length ? `<ul class="list">${rows.map(a => `<li><span>${esc(a.text)}</span><span class="small muted">${esc(ago(a.created_on))}</span></li>`).join("")}</ul>`
      : `<div class="empty">${tx("Nothing yet.")}</div>`}</div>
    <p class="small muted">${tx("That's everything — Community only ever shows people already in your circle.")}</p>`;
});

// ---------------------------------------------------------------- settings: privacy, sharing, sign-in and account
page("/settings", true, async view => {
  const p = await needProfile(view); if (!p) return;
  const [allShares, ids, info] = await Promise.all([list("Share", { owner_id: uid() }),
    api("/me/identities").catch(() => ({ identities: [], offered: [], password: true })), providersOffered()]);
  const shares = allShares.filter(s => s.status === "active" && !s.occasion_id);
  const parts = [["about_visibility", "About Me"], ["preferences_visibility", "Gift Preferences"], ["causes_visibility", "Causes"], ["goals_visibility", "Goals"]];
  const radios = (name, cur, opts) => `<div class="row">${Object.entries(opts).map(([k, label]) => `<label class="chip ${cur === k ? "on" : ""}" style="font-weight:500">
    <input type="radio" name="${name}" value="${k}" ${cur === k ? "checked" : ""} style="display:none" />${tx(label)}</label>`).join("")}</div>`;
  const linked = new Set((ids.identities || []).map(i => i.provider));
  const title = n => (info.providers.find(x => x.name === n) || { title: n }).title;
  view.innerHTML = `<h1>${tx("Privacy & sharing")}</h1><p class="muted">${tx("Choose who sees each part of your Gift Profile, and whom you share it with.")}</p>
    <div id="confirm-host"></div>
    <div class="card stack"><h2 style="margin:0">${tx("Profile sections")}</h2>
      ${parts.map(([f, label]) => `<div class="row spread"><b>${tx(label)}</b>${radios(f, p[f], VIS)}</div>`).join("")}
      <div class="row spread"><b>${tx("Who can find my profile")}</b>${radios("findable", p.findable, { link: "Anyone with the link", shared: "Shared only" })}</div>
      <div class="row spread"><span><b>${tx("Financial information")}</b><br><span class="small muted">${tx("Never shown, even if linked to a goal")}</span></span><span class="pill">${tx("Private")}</span></div>
      <div class="row"><button class="btn" id="sv">${tx("Save visibility")}</button></div></div>
    <div class="card stack" style="margin-top:16px"><h2 style="margin:0">${tx("Shared with")}</h2>
      <p class="small muted">${tx("People you've shared your whole profile with. Occasion pages have their own list.")}</p>
      <ul class="list">${shares.map(s => `<li><span>${esc(s.shared_with)}</span><button class="x" data-rs="${esc(s.share_id)}" data-w="${esc(s.shared_with)}" title="${tx("Stop sharing")}">×</button></li>`).join("") || `<li class="muted">${tx("Nobody yet.")}</li>`}</ul>
      <div class="row"><input id="sw" placeholder="${tx("Their Giftwise link name, e.g. mia")}" style="flex:1" /><button class="btn ghost" id="sh">${tx("Share my profile")}</button></div>
      ${p.handle_locked ? `<div class="small muted">${tx("Your link name {handle} is fixed now that you've shared, so links already sent keep working.", { handle: p.handle })}</div>` : ""}</div>
    <div class="card stack" style="margin-top:16px"><h2 style="margin:0">${tx("Ways to sign in")}</h2>
      <ul class="list"><li><span>${tx("Password")}</span><span class="pill">${ids.password ? tx("Set") : tx("Not set")}</span></li>
        ${(ids.identities || []).map(i => `<li><span>${esc(title(i.provider))}${i.email ? ` <span class="small muted">${esc(i.email)}</span>` : ""}</span>
          <button class="chip" data-unlink="${esc(i.provider)}">${tx("Unlink")}</button></li>`).join("")}</ul>
      ${info.providers.filter(x => !linked.has(x.name)).map(x => `<button class="btn ghost sso" data-link="${esc(x.name)}">${tx("Link {provider}", { provider: x.title })}</button>`).join("")}
      <div class="err" id="le" role="alert"></div></div>
    <div class="card stack" style="margin-top:16px"><h2 style="margin:0">${tx("Account")}</h2>
      <div class="field"><label for="em">${tx("Email (only you see it)")}</label><input id="em" type="email" value="${esc(p.email || "")}" /></div>
      <div class="row spread"><b>${tx("Email notifications")}</b>${radios("en", p.email_notifications ? "on" : "off", { on: "On", off: "Off" })}</div>
      <div class="row spread"><b>${tx("Language")}</b>${langPicker("lang-set")}</div>
      <div class="row"><button class="btn ghost" id="sa">${tx("Save account settings")}</button></div></div>
    <div class="card stack" style="margin-top:16px"><h2 style="margin:0">${tx("Your data")}</h2>
      <p class="muted">${tx("Ask for everything about you to be erased. Someone reviews it, then your profile, pages and gifts are anonymised.")}</p>
      <div class="row"><button class="btn ghost" id="er">${tx("Request erasure")}</button></div></div>`;
  view.querySelectorAll("label.chip input[type=radio]").forEach(r => r.onchange = () =>
    view.querySelectorAll(`[name="${r.name}"]`).forEach(x => x.parentElement.classList.toggle("on", x.checked)));
  const val = n => (view.querySelector(`[name="${n}"]:checked`) || {}).value;
  $("#lang-set").onchange = e => { setLang(e.target.value); saveLang(); route(); };
  $("#sv").onclick = async () => {
    const input = { profile_id: p.profile_id, findable: val("findable") }; parts.forEach(([f]) => input[f] = val(f));
    if (await act("set_profile_visibility", input, t("Save who can see each part of your profile?"))) route();
  };
  $("#sh").onclick = async () => {
    const w = $("#sw").value.trim().toLowerCase(); if (!w) return;
    if (await act("share_with", { handle: w }, t("Share your Gift Profile with {who}? They'll see the parts you've set to “Shared only” or “Public”.", { who: w }), { confirmLabel: t("Share") })) route();
  };
  view.querySelectorAll("[data-rs]").forEach(b => b.onclick = async () => {
    if (await act("remove_share", { share_id: Number(b.dataset.rs) }, t("Stop sharing your profile with {who}?", { who: b.dataset.w }), { confirmLabel: t("Stop sharing") })) route();
  });
  view.querySelectorAll("[data-link]").forEach(b => b.onclick = async () => {
    $("#le").textContent = "";
    const prov = info.providers.find(x => x.name === b.dataset.link);
    try {
      const fresh = await api("/auth/providers");
      const got = await providerSignIn(prov, fresh.nonce);
      const r = await api("/me/identities", { provider: prov.name, id_token: got.id_token, nonce: fresh.nonce });
      if (r.error) throw new Error(r.message || r.error);
      toast(t("{provider} linked — you can sign in with it now.", { provider: prov.title })); route();
    } catch (e) { $("#le").textContent = e.message; }
  });
  view.querySelectorAll("[data-unlink]").forEach(b => b.onclick = async () => {
    $("#le").textContent = "";
    try {
      const r = await api("/me/identities", { provider: b.dataset.unlink, remove: true });
      if (r.error) throw new Error(r.message || r.error);
      route();
    } catch (e) { $("#le").textContent = e.message; }
  });
  $("#sa").onclick = async () => {
    const on = val("en") === "on", email = $("#em").value.trim() || null;
    if (on && !email) return toast(t("Add your email address to get notifications by email."));
    if (await act("update_account_settings", { profile_id: p.profile_id, email_notifications: on, email },
      on ? t("Send your Giftwise notices to {email}?", { email }) : t("Turn email notifications off?"))) route();
  };
  $("#er").onclick = async () => { if (await act("request_erasure", {}, t("Ask for all your Giftwise data to be erased? This can't be undone once it's done."), { confirmLabel: t("Request erasure") })) route(); };
});

route();
