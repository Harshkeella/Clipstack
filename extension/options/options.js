import {
  DEFAULTS,
  loadSettings,
  saveSettings,
  checkHealth,
  loadTaxonomy,
  addCategory,
  addSubcategory,
  removeCategory,
  removeSubcategory
} from '../lib/client.js';

const $ = (id) => document.getElementById(id);

function setStatus(el, text, tone) {
  el.textContent = text || '';
  if (tone) el.dataset.tone = tone;
  else delete el.dataset.tone;
}

function currentSettings() {
  return {
    serverUrl: $('serverUrl').value.trim() || DEFAULTS.serverUrl,
    token: $('token').value,
    defaultMode: $('defaultMode').value,
    defaultTags: $('defaultTags').value.trim(),
    fallbackToDownloads: $('fallbackToDownloads').checked,
    downloadsSubfolder: $('downloadsSubfolder').value.trim() || DEFAULTS.downloadsSubfolder
  };
}

async function load() {
  const s = await loadSettings();
  $('serverUrl').value = s.serverUrl;
  $('token').value = s.token;
  $('defaultMode').value = s.defaultMode;
  $('defaultTags').value = s.defaultTags;
  $('fallbackToDownloads').checked = s.fallbackToDownloads;
  $('downloadsSubfolder').value = s.downloadsSubfolder;
  test();
  loadCategories();
}

async function save() {
  // Merge rather than replace: the taxonomy below is saved separately and is
  // not represented by any input in this form.
  const existing = await loadSettings();
  await saveSettings({ ...existing, ...currentSettings() });
  const el = $('saveStatus');
  setStatus(el, 'Settings saved.', 'ok');
  setTimeout(() => setStatus(el, ''), 3000);
}

// ---------------------------------------------------------------------------
// Categories and subcategories
// ---------------------------------------------------------------------------

let taxonomy = [];

function flash(message, tone) {
  const el = $('catStatus');
  setStatus(el, message, tone);
  if (tone === 'ok') setTimeout(() => setStatus(el, ''), 3000);
}

/** One category: its name, a Remove, and its subcategories as chips. */
function categoryRow(category) {
  const row = document.createElement('div');
  row.className = 'cats__cat';

  const head = document.createElement('div');
  head.className = 'cats__row';

  const name = document.createElement('span');
  name.className = 'cats__name';
  name.textContent = category.name;

  const count = document.createElement('span');
  count.className = 'cats__path';
  count.textContent = category.subcategories.length
    ? `${category.subcategories.length} subcategories`
    : 'no subcategories yet';

  const remove = document.createElement('button');
  remove.className = 'cats__remove';
  remove.type = 'button';
  remove.textContent = 'Remove';
  remove.addEventListener('click', async () => {
    taxonomy = await removeCategory(category.name);
    render();
    flash(`Removed "${category.name}".`, 'ok');
  });

  head.append(name, count, remove);
  row.append(head, subcategoryList(category));
  return row;
}

function subcategoryList(category) {
  const wrap = document.createElement('div');
  wrap.className = 'subs';

  for (const sub of category.subcategories) {
    const chip = document.createElement('span');
    chip.className = 'subs__chip';
    chip.textContent = sub;

    const x = document.createElement('button');
    x.className = 'subs__x';
    x.type = 'button';
    x.title = `Remove ${sub}`;
    x.textContent = '\u00d7';
    x.addEventListener('click', async () => {
      taxonomy = await removeSubcategory(category.name, sub);
      render();
      flash(`Removed "${sub}" from ${category.name}.`, 'ok');
    });

    chip.append(x);
    wrap.append(chip);
  }

  const input = document.createElement('input');
  input.className = 'subs__add';
  input.type = 'text';
  input.placeholder = '+ subcategory';
  input.addEventListener('keydown', async (e) => {
    if (e.key !== 'Enter') return;
    e.preventDefault();
    const result = await addSubcategory(category.name, input.value);
    if (!result.ok) {
      flash(result.error, 'err');
      return;
    }
    taxonomy = result.taxonomy;
    render();
    flash(`Added "${result.added}" to ${category.name}.`, 'ok');
  });

  wrap.append(input);
  return wrap;
}

function render() {
  const list = $('catList');
  list.replaceChildren();

  if (!taxonomy.length) {
    const empty = document.createElement('p');
    empty.className = 'cats__empty';
    empty.textContent = 'No categories yet. Add one below — clipping needs at least one of each.';
    list.append(empty);
    return;
  }

  for (const category of taxonomy) list.append(categoryRow(category));
}

async function loadCategories() {
  taxonomy = await loadTaxonomy();
  render();
}

async function addTopCategory() {
  const result = await addCategory($('catName').value);
  if (!result.ok) {
    flash(result.error, 'err');
    return;
  }
  taxonomy = result.taxonomy;
  $('catName').value = '';
  render();
  flash(`Added "${result.added}". Give it a subcategory next.`, 'ok');
}

async function test() {
  const el = $('testResult');
  setStatus(el, 'Checking…');

  const health = await checkHealth(currentSettings(), 3000);

  if (!health.up) {
    setStatus(
      el,
      `Can't reach it (${health.reason}). Is the container running? Try: docker compose up -d`,
      'err'
    );
    return;
  }
  if (!health.writable) {
    setStatus(el, `Connected, but ${health.vault} is not writable. Check VAULT_PATH and PUID/PGID.`, 'err');
    return;
  }
  if (health.configError) {
    setStatus(el, `Connected. Config problem: ${health.configError}`, 'err');
    return;
  }

  const auth = health.authRequired ? 'token required' : 'no token';
  setStatus(el, `Connected · vault ${health.vault} · ${health.rules} site rules · ${auth}`, 'ok');
}

$('save').addEventListener('click', save);
$('testConn').addEventListener('click', test);
$('catAdd').addEventListener('click', addTopCategory);

$('catName').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    addTopCategory();
  }
});

$('toggleToken').addEventListener('click', () => {
  const input = $('token');
  const showing = input.type === 'text';
  input.type = showing ? 'password' : 'text';
  $('toggleToken').textContent = showing ? 'Show' : 'Hide';
});

document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 's') {
    e.preventDefault();
    save();
  }
});

load();
