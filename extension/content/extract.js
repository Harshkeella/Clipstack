/*
 * extract.js — runs inside the page's tab (isolated world).
 *
 * Its only job is to hand over the rendered HTML of the current tab. All
 * content extraction happens server-side in trafilatura, so there is
 * deliberately no parsing, scoring or cleaning logic here.
 *
 * The value of running in the tab is that this HTML is post-render and
 * post-authentication: whatever the user can see, this captures.
 */

(() => {
  if (globalThis.__clipvault_extract) return; // already injected in this tab

  /** The page's <head>, minus scripts and styles, for metadata resolution. */
  function leanHead() {
    const head = document.head.cloneNode(true);
    head.querySelectorAll('script:not([type="application/ld+json"]), style, link[rel="stylesheet"]')
      .forEach((el) => el.remove());
    return head.innerHTML;
  }

  /** Selected HTML, or '' if nothing is selected. */
  function getSelectionHtml() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) return '';
    const container = document.createElement('div');
    for (let i = 0; i < sel.rangeCount; i++) {
      container.appendChild(sel.getRangeAt(i).cloneContents());
    }
    return container.innerHTML.trim();
  }

  /**
   * @param {{mode: 'article'|'selection'|'page'}} opts
   * @returns {{ok: boolean, html?: string, url?: string, mode?: string, error?: string}}
   */
  globalThis.__clipvault_extract = function (opts) {
    const mode = (opts && opts.mode) || 'article';
    const url = location.href;

    if (mode === 'selection') {
      const selection = getSelectionHtml();
      if (!selection) {
        return {
          ok: false,
          error: 'Nothing is selected on this page. Select some text, then clip again.'
        };
      }
      // Keep the real <head> so the server can still read title/author/date.
      return {
        ok: true,
        mode,
        url,
        html: `<!DOCTYPE html><html lang="${document.documentElement.lang || ''}">` +
              `<head>${leanHead()}</head><body>${selection}</body></html>`
      };
    }

    const html = document.documentElement.outerHTML;
    if (!html || html.length < 100) {
      return { ok: false, error: 'This page has no HTML to read. Reload the tab and try again.' };
    }

    return { ok: true, mode, url, html };
  };
})();
