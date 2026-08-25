/*
 * background.js — right-click menu and first-run setup. Nothing else.
 *
 * The real work happens in the popup, which is a document context and so can
 * create blob URLs for the download fallback. A service worker cannot.
 */

chrome.runtime.onInstalled.addListener((details) => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: 'clip-article',
      title: 'Clip article to vault',
      contexts: ['page']
    });
    chrome.contextMenus.create({
      id: 'clip-selection',
      title: 'Clip selection to vault',
      contexts: ['selection']
    });
  });

  if (details.reason === 'install') {
    chrome.runtime.openOptionsPage();
  }
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  const mode = info.menuItemId === 'clip-selection' ? 'selection' : 'article';
  await chrome.storage.session.set({ pendingMode: mode });
  try {
    await chrome.action.openPopup();
  } catch {
    // Needs Chrome 127+. Otherwise the user clicks the toolbar icon.
  }
});
