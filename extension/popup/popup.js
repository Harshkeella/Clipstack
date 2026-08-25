import {
  loadSettings,
  checkHealth,
  sendClip,
  previewClip,
  loadTaxonomy,
  addCategory,
  addSubcategory,
  fallbackFile,
  safeFilename
} from '../lib/client.js';

const $ = (id) => document.getElementById(id);

const els = {
  loading: $('loading'),
  error: $('error'),
  form: $('form'),
  title: $('title'),
  tags: $('tags'),
  category: $('category'),
  subcategory: $('subcategory'),
  newCat: $('newCategory'),
  newCatName: $('newCategoryName'),
  newCatAdd: $('newCategoryAdd'),
  newCatCancel: $('newCategoryCancel'),
  filename: $('filename'),
  preview: $('previewText'),
  stats: $('stats'),
  dest: $('dest'),
  status: $('status'),
  save: $('save'),
  dot: $('serverDot'),
  options: $('openOptions')
};

const state = {
  settings: null,
  tab: null,
  mode: 'article',
  extracted: null,  // { html, url, mode } captured from the tab
  preview: null,    // the server's /preview response
  taxonomy: [],     // [{ name, subcategories: [] }] from extension storage
  addingFor: null,  // 'category' | 'subcategory' while the add row is open
  health: null,
  busy: false
};

// ---------------------------------------------------------------------------

function setStatus(text, tone) {
  els.status.textContent = text || '';
  if (tone) els.status.dataset.tone = tone;
  else delete els.status.dataset.tone;
}

function showError(message) {
  els.loading.hidden = true;
  els.form.hidden = true;
  els.error.hidden = false;
  els.error.textContent = message;
  els.save.disabled = true;
}

function isRestricted(url) {
  return (
    !url ||
    /^(chrome|edge|about|devtools|view-source|chrome-extension|moz-extension):/i.test(url) ||
    url.startsWith('https://chromewebstore.google.com') ||
    url.startsWith('https://chrome.google.com/webstore')
  );
}

// ---------------------------------------------------------------------------
// Server status
// ---------------------------------------------------------------------------

async function refreshHealth() {
  els.dot.dataset.state = 'checking';
  els.dot.title = 'Checking clip server…';

  const health = await checkHealth(state.settings);
  state.health = health;

  if (health.up && health.writable) {
    els.dot.dataset.state = 'up';
    els.dot.title = `Clip server up · vault ${health.vault} · ${health.rules} site rules`;
  } else if (health.up) {
    els.dot.dataset.state = 'down';
    els.dot.title = `Clip server up but the vault is not writable (${health.vault})`;
  } else {
    els.dot.dataset.state = 'down';
    els.dot.title = `Clip server unreachable: ${health.reason}`;
  }

  refreshDest();
}

function refreshDest() {
  const h = state.health;
  const name = els.filename.value.trim();

  els.dest.replaceChildren();

  if (h?.up && h.writable) {
    // Every clip lands in the same folder now. What it is *about* is recorded
    // in the note's frontmatter instead, so there is one path to show.
    const bits = [h.vault];
    const folder = state.preview?.subfolder || '';
    if (folder) bits.push(folder);
    els.dest.append(bits.join(' / ') + ' / ');

    const stem = name || state.preview?.filename || '';
    const b = document.createElement('b');
    b.textContent = stem ? safeFilename(stem) + '.md' : '(server decides)';
    els.dest.append(b);

    const chosen = chosenPair();
    if (chosen) {
      const meta = document.createElement('span');
      meta.className = 'dest__meta';
      meta.textContent = `${chosen.category} › ${chosen.subcategory}`;
      els.dest.append(document.createElement('br'), meta);
    }
  } else if (h?.up) {
    els.dest.append('Server is up but cannot write to ' + h.vault);
  } else if (state.settings.fallbackToDownloads) {
    els.dest.append('Server down — will save to Downloads/' + state.settings.downloadsSubfolder);
  } else {
    els.dest.append('Server down. Start the container, or turn on the Downloads fallback.');
  }
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

async function extract(mode) {
  els.error.hidden = true;
  els.form.hidden = true;
  els.loading.hidden = false;
  els.loading.textContent = mode === 'page' ? 'Reading the whole page…' : 'Reading the page…';
  els.save.disabled = true;
  state.preview = null;

  try {
    await chrome.scripting.executeScript({
      target: { tabId: state.tab.id },
      files: ['content/extract.js']
    });
  } catch {
    showError('Chrome will not let the extension run on this page. Open a normal web page and try again.');
    return;
  }

  let results;
  try {
    results = await chrome.scripting.executeScript({
      target: { tabId: state.tab.id },
      func: (opts) => globalThis.__clipvault_extract(opts),
      args: [{ mode }]
    });
  } catch (e) {
    showError('Extraction failed: ' + (e?.message || String(e)));
    return;
  }

  const data = results?.[0]?.result;
  if (!data) {
    showError('The page returned nothing. Reload the tab and try again.');
    return;
  }
  if (data.ok === false) {
    showError(data.error);
    return;
  }

  state.extracted = data;

  // The extractor lives on the server now, so the note has to be fetched
  // rather than built here.
  els.loading.textContent = 'Extracting…';

  try {
    state.preview = await previewClip(state.settings, buildPayload());
  } catch (e) {
    if (e.unreachable) {
      // The HTML is captured either way, so let the user save it through the
      // Downloads fallback instead of blocking on a preview we cannot get.
      els.dot.dataset.state = 'down';
      els.loading.hidden = true;
      els.form.hidden = false;
      els.title.value = '';
      els.preview.textContent = '';
      updateSaveState();
      els.stats.textContent = `${Math.round(data.html.length / 1024)} KB of HTML captured`;
      setStatus('Clip server is down — no preview. Saving will keep the raw HTML.');
      refreshDest();
      return;
    }
    showError(e?.message || String(e));
    return;
  }

  els.loading.hidden = true;
  els.form.hidden = false;
  els.title.value = state.preview.title || '';
  updateSaveState();

  // Surface anything other than the normal path — a page or selection
  // strategy is worth eyeballing in the preview.
  const strategy = state.preview.strategy;
  setStatus(strategy && strategy !== 'trafilatura (article)' ? `Extracted via ${strategy}` : '');

  refreshPreview();
}

function refreshPreview() {
  const p = state.preview;
  if (!p) return;
  els.preview.textContent = p.markdown;
  els.stats.textContent = `${p.word_count.toLocaleString()} words · ${Math.round(
    p.markdown.length / 1024
  )} KB`;
  refreshDest();
}

// ---------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------

// --- category / subcategory -------------------------------------------------

const NEW = '__new__';

/** The real value of a select, ignoring the placeholder and the "add" entry. */
function pick(select) {
  const value = select.value;
  return value && value !== NEW ? value : '';
}

/** Both halves, or null until both are chosen. */
function chosenPair() {
  const category = pick(els.category);
  const subcategory = pick(els.subcategory);
  return category && subcategory ? { category, subcategory } : null;
}

function fillSelect(select, values, { placeholder, addLabel, selected }) {
  select.replaceChildren();

  const first = document.createElement('option');
  first.value = '';
  first.disabled = true;
  first.textContent = placeholder;
  select.append(first);

  for (const value of values) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = value;
    select.append(option);
  }

  if (addLabel) {
    const add = document.createElement('option');
    add.value = NEW;
    add.textContent = addLabel;
    select.append(add);
  }

  select.value = selected && values.includes(selected) ? selected : '';
  if (select.selectedIndex === -1) select.value = '';
}

function populateCategories(selected = pick(els.category)) {
  fillSelect(els.category, state.taxonomy.map((c) => c.name), {
    placeholder: 'Choose…',
    addLabel: '＋ New category…',
    selected
  });
  populateSubcategories();
}

function populateSubcategories(selected = pick(els.subcategory)) {
  const category = pick(els.category);
  const entry = state.taxonomy.find((c) => c.name === category);

  // Nothing to choose from until a category is picked — and a category with no
  // subcategories yet still needs its "add" entry, or it would be a dead end.
  els.subcategory.disabled = !category;
  fillSelect(els.subcategory, entry ? entry.subcategories : [], {
    placeholder: category ? 'Choose…' : 'Pick a category first',
    addLabel: category ? '＋ New subcategory…' : '',
    selected
  });

  updateSaveState();
}

/** Both fields are compulsory, so Save waits for both. */
function updateSaveState() {
  els.save.disabled = !state.extracted || state.busy || !chosenPair();
}

async function loadTaxonomyIntoUi(selectCategory, selectSub) {
  state.taxonomy = await loadTaxonomy();
  populateCategories(selectCategory);
  if (selectSub) populateSubcategories(selectSub);
}

// --- adding one from the popup ---------------------------------------------

const HINTS = {
  category: 'Saved for next time. Manage the full list in Settings.',
  subcategory: 'Added under the category above. Manage the full list in Settings.'
};

function showNewCategory(kind) {
  state.addingFor = kind;
  els.newCat.hidden = !kind;
  setNewCategoryHint('');
  if (kind) {
    els.newCatName.value = '';
    els.newCatName.placeholder = kind === 'category' ? 'Category name' : 'Subcategory name';
    els.newCatName.focus();
  }
}

function setNewCategoryHint(message) {
  const hint = els.newCat.querySelector('.newcat__hint');
  if (message) {
    hint.textContent = message;
    hint.dataset.tone = 'err';
  } else {
    hint.textContent = HINTS[state.addingFor] || HINTS.category;
    delete hint.dataset.tone;
  }
}

async function commitNewCategory() {
  const kind = state.addingFor;
  const name = els.newCatName.value;

  const result =
    kind === 'subcategory'
      ? await addSubcategory(pick(els.category), name)
      : await addCategory(name);

  if (!result.ok) {
    setNewCategoryHint(result.error);
    return;
  }

  state.taxonomy = result.taxonomy;

  if (kind === 'subcategory') {
    populateSubcategories(result.added);
  } else {
    // Select the new category, then leave the subcategory open — a brand new
    // category has none yet, so the next step is adding one.
    populateCategories(result.added);
  }

  showNewCategory(null);
  updateSaveState();
  refreshDest();
}

function buildPayload() {
  const d = state.extracted;

  // title goes out empty unless the user edited it, so the server's extracted
  // title wins by default.
  const payload = {
    html: d.html,
    url: d.url,
    mode: d.mode,
    title: els.title.value || '',
    tags: els.tags.value.split(',').map((t) => t.trim()).filter(Boolean)
  };

  // Frontmatter, not routing. Blank during the first preview, which is fine —
  // only /clip insists on them.
  payload.category = pick(els.category);
  payload.subcategory = pick(els.subcategory);

  const name = els.filename.value.trim();
  if (name) payload.filename = name;

  return payload;
}

async function saveToDownloads(payload) {
  const file = fallbackFile(payload);
  const blob = new Blob([file.contents], { type: file.type });
  const url = URL.createObjectURL(blob);
  const path = `${state.settings.downloadsSubfolder}/${safeFilename(
    els.title.value || 'clipped-page'
  )}${file.extension}`;

  const id = await chrome.downloads.download({
    url,
    filename: path,
    conflictAction: 'uniquify',
    saveAs: false
  });

  await new Promise((resolve) => {
    const done = (delta) => {
      if (delta.id === id && delta.state?.current === 'complete') {
        chrome.downloads.onChanged.removeListener(done);
        resolve();
      }
    };
    chrome.downloads.onChanged.addListener(done);
    setTimeout(resolve, 4000);
  });

  URL.revokeObjectURL(url);
  return path;
}

async function save() {
  if (state.busy || !state.extracted) return;
  if (!chosenPair()) {
    setStatus('Pick a category and a subcategory first.', 'err');
    return;
  }
  state.busy = true;
  els.save.disabled = true;
  setStatus('Sending…');

  const payload = buildPayload();

  try {
    const result = await sendClip(state.settings, payload);
    const assets =
      result.assets_found > 0
        ? ` · ${result.assets_saved}/${result.assets_found} images`
        : '';
    setStatus(`Saved ${result.path}${assets}`, 'ok');
    els.dot.dataset.state = 'up';
  } catch (e) {
    if (e.unreachable && state.settings.fallbackToDownloads) {
      els.dot.dataset.state = 'down';
      try {
        const path = await saveToDownloads(payload);
        setStatus(`Server down — saved raw HTML to Downloads/${path}`, 'ok');
      } catch (inner) {
        setStatus('Both routes failed: ' + (inner?.message || String(inner)), 'err');
      }
    } else {
      if (e.unreachable) els.dot.dataset.state = 'down';
      setStatus(e?.message || String(e), 'err');
    }
  } finally {
    state.busy = false;
    updateSaveState();
  }
}

// ---------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------

function setMode(mode, reExtract = true) {
  state.mode = mode;
  document.querySelectorAll('.modes__btn').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.mode === mode));
  });
  if (reExtract) extract(mode);
}

async function init() {
  state.settings = await loadSettings();
  els.tags.value = state.settings.defaultTags;

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  state.tab = tab;

  refreshHealth();

  // Local storage, so this is instant and the dropdowns are ready before the
  // page has even been read.
  await loadTaxonomyIntoUi();

  if (!tab || isRestricted(tab.url)) {
    showError('This page is off limits to extensions. Open a normal web page and try again.');
    return;
  }

  const { pendingMode } = await chrome.storage.session.get('pendingMode');
  if (pendingMode) await chrome.storage.session.remove('pendingMode');

  setMode(pendingMode || state.settings.defaultMode, false);
  await extract(state.mode);
}

document.querySelectorAll('.modes__btn').forEach((btn) => {
  btn.addEventListener('click', () => setMode(btn.dataset.mode));
});

['input', 'change'].forEach((evt) => {
  els.filename.addEventListener(evt, refreshDest);
});

els.category.addEventListener('change', () => {
  if (els.category.value === NEW) {
    showNewCategory('category');
  } else {
    showNewCategory(null);
    populateSubcategories(''); // a different category means a different list
  }
  updateSaveState();
  refreshDest();
});

els.subcategory.addEventListener('change', () => {
  if (els.subcategory.value === NEW) showNewCategory('subcategory');
  else showNewCategory(null);
  updateSaveState();
  refreshDest();
});

els.newCatAdd.addEventListener('click', commitNewCategory);
els.newCatCancel.addEventListener('click', () => {
  // Put the select that opened this back on its placeholder.
  const select = state.addingFor === 'subcategory' ? els.subcategory : els.category;
  select.value = '';
  showNewCategory(null);
  updateSaveState();
  refreshDest();
});

// Enter in the name box commits it, rather than saving the clip.
els.newCatName.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    e.stopPropagation();
    commitNewCategory();
  }
});

els.save.addEventListener('click', save);
els.options.addEventListener('click', () => chrome.runtime.openOptionsPage());

document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    save();
  }
});

init();
