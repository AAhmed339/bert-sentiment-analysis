const TRANSFORMERS_JS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const MODEL = "Xenova/distilbert-base-uncased-finetuned-sst-2-english";
const REVISION = "0b6928efcb76139cae2c6881d49cda67fe119f42";

const EXAMPLES = [
  "I really love this movie",
  "This film is terrible",
  "Amazing acting and story",
  "I will never watch this again",
  "Not bad at all, actually quite charming",
];

const T = {
  en: {
    kicker: "Transformer NLP · DistilBERT · SST-2",
    title: "Sentiment, read closely",
    lede: "A DistilBERT model fine-tuned on movie reviews decides whether English text is positive or negative. It runs entirely in your browser, and it shows which words moved the decision.",
    tryTitle: "Try a sentence", inputLabel: "English text to analyse", analyse: "Analyse",
    hint: "The model reads English only. Interface text is translated; predictions are not.",
    negative: "Negative", positive: "Positive", NEGATIVE: "Negative", POSITIVE: "Positive",
    wordsTitle: "Which words mattered",
    wordsHint: "Each word is removed in turn and the sentence is scored again. Green words pushed toward positive, red words toward negative; stronger colour means a bigger shift.",
    batchTitle: "Score a list", batchLede: "One sentence per line, up to 50 lines.", scoreAll: "Score all",
    colText: "Text", colLabel: "Label", colPos: "P(positive)",
    evalTitle: "How good is it?",
    evalLede: "Measured with the Python model on the 872-sentence SST-2 validation split, with the model and dataset pinned to exact revisions.",
    cmTitle: "Confusion matrix", missTitle: "Confident mistakes",
    missHint: "Highest-confidence errors. Most involve contrast, irony or negation spread across a long sentence.",
    role: "Data Analytics | Business Intelligence | Artificial Intelligence",
    modelNote: "Browser model: 8-bit ONNX export of the same checkpoint, so scores can differ slightly from the Python version.",
    loading: (p) => `Downloading model… ${p}%`, warming: "Loading model…", thinking: "Reading…",
    ready: (ms) => `Done in ${ms} ms`, empty: "Type a sentence first.",
    failed: "The model could not be loaded. Check your connection and try again.",
    confidence: (c) => `${c}% confident`, probs: (p, n) => `P(positive) ${p} · P(negative) ${n}`,
    accuracy: "Accuracy", macroF1: "Macro F1", errors: "Misclassified", ece: "Calibration error (ECE)",
    actual: "Actual", predicted: "Predicted", ofRow: "of row", lang: "العربية", wasLabelled: "Labelled",
    noData: "Evaluation results are not available.",
  },
  ar: {
    kicker: "معالجة اللغة بالمحوّلات · DistilBERT · SST-2",
    title: "قراءة المشاعر عن قرب",
    lede: "نموذج DistilBERT مدرَّب على مراجعات الأفلام يحدد هل النص الإنجليزي إيجابي أو سلبي. يعمل بالكامل داخل متصفحك، ويوضح الكلمات التي أثّرت في القرار.",
    tryTitle: "جرّب جملة", inputLabel: "نص إنجليزي للتحليل", analyse: "حلّل",
    hint: "النموذج يقرأ الإنجليزية فقط. الواجهة مترجمة، أما التصنيف فيعمل على النص الإنجليزي.",
    negative: "سلبي", positive: "إيجابي", NEGATIVE: "سلبي", POSITIVE: "إيجابي",
    wordsTitle: "الكلمات المؤثرة",
    wordsHint: "تُحذف كل كلمة على حدة ثم يُعاد تقييم الجملة. الأخضر دفع نحو الإيجابي والأحمر نحو السلبي، وكلما كان اللون أقوى كان الأثر أكبر.",
    batchTitle: "تقييم قائمة", batchLede: "جملة في كل سطر، بحد أقصى 50 سطرًا.", scoreAll: "قيّم الكل",
    colText: "النص", colLabel: "التصنيف", colPos: "احتمال الإيجابي",
    evalTitle: "ما مدى دقته؟",
    evalLede: "قيس بنموذج بايثون على مجموعة التحقق في SST-2 (872 جملة)، مع تثبيت إصدار النموذج والبيانات.",
    cmTitle: "مصفوفة الالتباس", missTitle: "أخطاء بثقة عالية",
    missHint: "أعلى الأخطاء ثقة. أغلبها جمل فيها مقارنة أو سخرية أو نفي ممتد.",
    role: "تحليل البيانات | ذكاء الأعمال | الذكاء الاصطناعي",
    modelNote: "نموذج المتصفح نسخة ONNX مضغوطة بدقة 8 بت من النموذج نفسه، لذلك قد تختلف الدرجات قليلًا عن نسخة بايثون.",
    loading: (p) => `جارٍ تنزيل النموذج… ${p}%`, warming: "جارٍ تحميل النموذج…", thinking: "جارٍ التحليل…",
    ready: (ms) => `اكتمل خلال ${ms} ms`, empty: "اكتب جملة أولًا.",
    failed: "تعذّر تحميل النموذج. تحقق من الاتصال وحاول مرة أخرى.",
    confidence: (c) => `بثقة ${c}%`, probs: (p, n) => `احتمال الإيجابي ${p} · احتمال السلبي ${n}`,
    accuracy: "الدقة", macroF1: "متوسط F1", errors: "تصنيفات خاطئة", ece: "خطأ المعايرة (ECE)",
    actual: "الفعلي", predicted: "المتوقع", ofRow: "من الصف", lang: "English", wasLabelled: "التصنيف الصحيح",
    noData: "نتائج التقييم غير متاحة.",
  },
};

let lang = new URLSearchParams(location.search).get("lang") === "ar" ? "ar" : "en";
const $ = (id) => document.getElementById(id);
const t = (k, ...a) => (typeof T[lang][k] === "function" ? T[lang][k](...a) : T[lang][k]);

let classifier = null;
let lastResult = null;
let evalData = null;

let lastStatus = null;
function setStatus(msg, isError = false, key = null) {
  lastStatus = key ? { key, isError } : null;
  $("status").textContent = msg;
  $("status").classList.toggle("error", isError);
}

async function getClassifier() {
  if (classifier) return classifier;
  const progress = {};
  setStatus(t("warming"));
  const { pipeline, env } = await import(TRANSFORMERS_JS);
  env.allowLocalModels = false;
  classifier = await pipeline("sentiment-analysis", MODEL, {
    revision: REVISION,
    dtype: "q8",
    progress_callback: (e) => {
      if (e.status === "progress" && e.total) {
        progress[e.file] = [e.loaded, e.total];
        const [l, tot] = Object.values(progress).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        setStatus(t("loading", Math.round((100 * l) / tot)));
      }
    },
  });
  return classifier;
}

async function positiveProbs(texts) {
  const clf = await getClassifier();
  const out = await clf(texts, { top_k: 2 });
  const rows = texts.length === 1 && !Array.isArray(out[0]) ? [out] : out;
  return rows.map((r) => r.find((x) => x.label === "POSITIVE").score);
}

function clean(text) {
  return text.split(/\s+/).filter(Boolean).join(" ");
}

async function analyse() {
  const text = clean($("input").value);
  if (!text) return setStatus(t("empty"), true, ["empty"]);
  $("run").disabled = true;
  try {
    const t0 = performance.now();
    const words = text.split(" ");
    const variants = [text, ...(words.length > 1 ? words.map((_, i) => words.filter((_, j) => j !== i).join(" ")) : [])];
    await getClassifier();
    setStatus(t("thinking"));
    const probs = await positiveProbs(variants);
    const base = probs[0];
    const weights = words.length > 1 ? probs.slice(1).map((p) => base - p) : [base - 0.5];
    lastResult = { text, words, weights, pos: base };
    renderResult();
    const ms = Math.round(performance.now() - t0);
    setStatus(t("ready", ms), false, ["ready", ms]);
  } catch (err) {
    console.error(err);
    classifier = null;
    setStatus(t("failed"), true, ["failed"]);
  } finally {
    $("run").disabled = false;
  }
}

function renderResult() {
  if (!lastResult) return;
  const { words, weights, pos } = lastResult;
  const label = pos >= 0.5 ? "POSITIVE" : "NEGATIVE";
  const box = $("result");
  box.hidden = false;
  box.classList.toggle("is-pos", label === "POSITIVE");
  box.classList.toggle("is-neg", label === "NEGATIVE");
  $("label").textContent = t(label);
  $("conf").textContent = t("confidence", (100 * Math.max(pos, 1 - pos)).toFixed(1));
  $("probs").textContent = t("probs", pos.toFixed(4), (1 - pos).toFixed(4));
  $("marker").style.left = `${(pos * 100).toFixed(1)}%`;
  const max = Math.max(0.05, ...weights.map(Math.abs));
  $("words").replaceChildren(
    ...words.map((w, i) => {
      const s = document.createElement("span");
      const a = Math.min(1, Math.abs(weights[i]) / max);
      const rgb = weights[i] >= 0 ? "31,111,92" : "178,64,46";
      s.className = "w";
      s.textContent = w;
      s.style.background = `rgba(${rgb},${(a * 0.55).toFixed(3)})`;
      s.style.borderBottomColor = `rgba(${rgb},${a.toFixed(3)})`;
      s.title = `${weights[i] >= 0 ? "+" : ""}${weights[i].toFixed(3)}`;
      return s;
    }),
  );
}

async function scoreBatch() {
  const lines = $("batchInput").value.split("\n").map(clean).filter(Boolean).slice(0, 50);
  if (!lines.length) return;
  $("batchRun").disabled = true;
  try {
    const probs = await positiveProbs(lines);
    const body = $("batchTable").tBodies[0];
    body.replaceChildren(
      ...lines.map((line, i) => {
        const p = probs[i];
        const tr = document.createElement("tr");
        const lab = p >= 0.5 ? "POSITIVE" : "NEGATIVE";
        tr.innerHTML = `<td class="text" dir="ltr"></td><td><span class="tag ${lab === "POSITIVE" ? "pos" : "neg"}" data-label="${lab}"></span></td><td class="num">${p.toFixed(4)}<span class="bar"><i style="width:${(p * 100).toFixed(1)}%"></i></span></td>`;
        tr.cells[0].textContent = line;
        tr.querySelector(".tag").textContent = t(lab);
        return tr;
      }),
    );
    $("batchTable").hidden = false;
    setStatus("");
  } catch (err) {
    console.error(err);
    classifier = null;
    setStatus(t("failed"), true, ["failed"]);
  } finally {
    $("batchRun").disabled = false;
  }
}

function parseCSV(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (c === '"') quoted = false;
      else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ",") { row.push(field); field = ""; }
    else if (c === "\n") { row.push(field); rows.push(row); row = []; field = ""; }
    else if (c !== "\r") field += c;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  return rows;
}

async function loadEval() {
  try {
    const [m, csv] = await Promise.all([
      fetch("data/metrics.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch("data/errors.csv").then((r) => (r.ok ? r.text() : "")),
    ]);
    const rows = parseCSV(csv).slice(1).filter((r) => r.length === 4);
    evalData = { m, misses: rows.slice(0, 5) };
  } catch {
    evalData = null;
  }
  renderEval();
}

function renderEval() {
  if (!evalData) {
    $("stats").textContent = t("noData");
    return;
  }
  const { m, misses } = evalData;
  const wrong = m.confusion_matrix.rows_true_cols_pred[0][1] + m.confusion_matrix.rows_true_cols_pred[1][0];
  const stat = (v, k) => `<div class="stat"><b><span dir="ltr">${v}</span></b><span>${t(k)}</span></div>`;
  $("stats").innerHTML =
    stat(`${(m.accuracy * 100).toFixed(2)}%`, "accuracy") +
    stat(m.macro_f1.toFixed(3), "macroF1") +
    stat(`${wrong} / ${m.n}`, "errors") +
    stat(m.ece_10_bins.toFixed(3), "ece");
  const cm = m.confusion_matrix.rows_true_cols_pred;
  const L = m.confusion_matrix.labels;
  const cell = (i, j) => {
    const share = ((100 * cm[i][j]) / (cm[i][0] + cm[i][1])).toFixed(1);
    return `<td class="${i === j ? "hit" : "miss"}">${cm[i][j]}<small>${share}% ${t("ofRow")}</small></td>`;
  };
  $("cm").innerHTML =
    `<tr><th>${t("actual")} ↓ / ${t("predicted")} →</th><th>${t(L[0])}</th><th>${t(L[1])}</th></tr>` +
    `<tr><th>${t(L[0])}</th>${cell(0, 0)}${cell(0, 1)}</tr>` +
    `<tr><th>${t(L[1])}</th>${cell(1, 0)}${cell(1, 1)}</tr>`;
  $("misses").replaceChildren(
    ...misses.map(([text, truth, pred, conf]) => {
      const li = document.createElement("li");
      li.textContent = text;
      const s = document.createElement("small");
      s.textContent = `${t("wasLabelled")}: ${t(truth)} · ${t("predicted")}: ${t(pred)} (${(conf * 100).toFixed(2)}%)`;
      li.append(s);
      return li;
    }),
  );
}

function applyLang() {
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const v = T[lang][el.dataset.i18n];
    if (typeof v === "string") el.textContent = v;
  });
  $("lang").textContent = t("lang");
  $("lang").setAttribute("aria-label", lang === "ar" ? "Switch to English" : "التبديل إلى العربية");
  document.querySelectorAll(".tag[data-label]").forEach((el) => (el.textContent = t(el.dataset.label)));
  if (lastStatus) setStatus(t(...lastStatus.key), lastStatus.isError, lastStatus.key);
  renderResult();
  if (evalData !== undefined) renderEval();
}

$("lang").addEventListener("click", () => {
  lang = lang === "en" ? "ar" : "en";
  const url = new URL(location.href);
  url.searchParams.set("lang", lang);
  history.replaceState(null, "", url);
  applyLang();
});
$("run").addEventListener("click", analyse);
$("batchRun").addEventListener("click", scoreBatch);
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) analyse();
});
$("examples").replaceChildren(
  ...EXAMPLES.map((ex) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.dir = "ltr";
    b.lang = "en";
    b.textContent = ex;
    b.addEventListener("click", () => { $("input").value = ex; analyse(); });
    return b;
  }),
);

applyLang();
loadEval();
analyse();
