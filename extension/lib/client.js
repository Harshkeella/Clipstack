/*
 * client.js — settings plus everything that talks to the clip server.
 *
 * The extension is deliberately thin. It reads the page and posts JSON.
 * Templates, file naming, per-site routing and image handling all live in
 * Python, where they are easier to change.
 */

export const DEFAULTS = {
  serverUrl: 'http://127.0.0.1:8765',
  token: '',
  defaultMode: 'article',
  defaultTags: '',
  fallbackToDownloads: true,
  downloadsSubfolder: 'Clips',
  // What a clip can be about: [{ name, subcategories: [] }]. Written into the
  // note's frontmatter, never used to choose a folder. Lives here rather than
  // in config.yaml because the container mounts that file read-only and
  // rewriting it from code would flatten the comments in it.
  taxonomy: [
    { name: 'Work', subcategories: ['AI', 'Database'] },
    { name: 'News', subcategories: ['Political', 'Sports'] },
    { name: 'Entertainment', subcategories: ['Movies', 'Songs'] }
  ]
};

export async function loadSettings() {
  const { settings } = await chrome.storage.local.get('settings');
  return { ...DEFAULTS, ...(settings || {}) };
}

export async function saveSettings(settings) {
  await chrome.storage.local.set({ settings });
}

// --- taxonomy ---------------------------------------------------------------
// One list of categories, each holding its own subcategories. Both are written
// into the note's frontmatter and both are compulsory when clipping.

/** The whole taxonomy, as [{ name, subcategories: [] }]. */
export async function loadTaxonomy() {
  const settings = await loadSettings();
  const raw = Array.isArray(settings.taxonomy) ? settings.taxonomy : [];
  return raw
    .filter((c) => c && typeof c.name === 'string')
    .map((c) => ({
      name: c.name,
      subcategories: Array.isArray(c.subcategories) ? c.subcategories.filter(Boolean) : []
    }));
}

/**
 * Replace it. Read-modify-write against current storage so the popup can save
 * without clobbering settings edited in Options.
 */
export async function saveTaxonomy(taxonomy) {
  const settings = await loadSettings();
  await saveSettings({ ...settings, taxonomy });
  return taxonomy;
}

/** Tidy a name for use as a frontmatter value. */
function cleanName(name) {
  return String(name || '').replace(/\s+/g, ' ').trim().slice(0, 60);
}

/** Add a category. Returns { ok, taxonomy, added } or { ok: false, error }. */
export async function addCategory(name) {
  const clean = cleanName(name);
  if (!clean) return { ok: false, error: 'Give the category a name.' };

  const taxonomy = await loadTaxonomy();
  if (taxonomy.some((c) => c.name.toLowerCase() === clean.toLowerCase())) {
    return { ok: false, error: `"${clean}" already exists.` };
  }

  const next = [...taxonomy, { name: clean, subcategories: [] }];
  await saveTaxonomy(next);
  return { ok: true, taxonomy: next, added: clean };
}

/** Add a subcategory under an existing category. */
export async function addSubcategory(categoryName, name) {
  const clean = cleanName(name);
  if (!clean) return { ok: false, error: 'Give the subcategory a name.' };

  const taxonomy = await loadTaxonomy();
  const category = taxonomy.find((c) => c.name === categoryName);
  if (!category) return { ok: false, error: 'Pick a category first.' };

  if (category.subcategories.some((s) => s.toLowerCase() === clean.toLowerCase())) {
    return { ok: false, error: `"${clean}" is already in ${category.name}.` };
  }

  category.subcategories = [...category.subcategories, clean];
  await saveTaxonomy(taxonomy);
  return { ok: true, taxonomy, added: clean };
}

/** Remove a whole category, subcategories and all. */
export async function removeCategory(name) {
  return saveTaxonomy((await loadTaxonomy()).filter((c) => c.name !== name));
}

/** Remove one subcategory from a category. */
export async function removeSubcategory(categoryName, name) {
  const taxonomy = await loadTaxonomy();
  const category = taxonomy.find((c) => c.name === categoryName);
  if (category) category.subcategories = category.subcategories.filter((s) => s !== name);
  return saveTaxonomy(taxonomy);
}

/** Strip a trailing slash so we never build a URL with a double slash. */
function base(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

/** Is the server up, and can it write to the vault? */
export async function checkHealth(settings, timeoutMs = 2500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const resp = await fetch(base(settings.serverUrl) + '/health', {
      signal: controller.signal
    });
    if (!resp.ok) {
      return { up: false, reason: `Server answered ${resp.status}` };
    }
    const data = await resp.json();
    return {
      up: true,
      vault: data.vault,
      writable: data.vault_writable,
      authRequired: data.auth_required,
      rules: data.site_rules,
      configError: data.config_error
    };
  } catch (e) {
    return {
      up: false,
      reason: e.name === 'AbortError' ? 'No response' : 'Not reachable'
    };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * POST JSON to the clip server. Throws with a readable message on failure;
 * a network-level failure carries `.unreachable` so callers can fall back.
 */
async function postJson(settings, path, payload) {
  const headers = { 'Content-Type': 'application/json' };
  if (settings.token) headers['X-Clip-Token'] = settings.token;

  let resp;
  try {
    resp = await fetch(base(settings.serverUrl) + path, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload)
    });
  } catch {
    const err = new Error('Clip server is not reachable.');
    err.unreachable = true;
    throw err;
  }

  if (resp.status === 401) {
    throw new Error('Server rejected the token. Check it in Settings.');
  }
  if (!resp.ok) {
    let detail = `Server returned ${resp.status}`;
    try {
      const body = await resp.json();
      if (body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch { /* keep the status-code message */ }
    throw new Error(detail);
  }

  return resp.json();
}

/** Extract and write. */
export async function sendClip(settings, payload) {
  return postJson(settings, '/clip', payload);
}

/** Extract without writing, so the popup can show the note first. */
export async function previewClip(settings, payload) {
  return postJson(settings, '/preview', payload);
}

/**
 * Last resort when the container is down. There is no extractor in the browser
 * any more, so save the raw HTML rather than lose the clip. It can be
 * re-processed later.
 */
export function fallbackFile(payload) {
  return {
    contents: payload.html,
    extension: '.html',
    type: 'text/html;charset=utf-8'
  };
}

export function safeFilename(name) {
  const out = String(name || '')
    .replace(/[\\/:*?"<>|]/g, '-')
    .replace(/[\u0000-\u001f\u007f]/g, '')
    .replace(/\s+/g, ' ')
    .replace(/^[.\s]+|[.\s]+$/g, '')
    .slice(0, 180)
    .trim();
  return out || 'clipped-note';
}
