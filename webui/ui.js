/* ChuX Studio · Atelier Grid interaction layer.
   Presentation only: no API or data mutation lives here. */
(function () {
  'use strict';
  var doc = document;
  var root = doc.documentElement;
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  function $(selector, scope) { return (scope || doc).querySelector(selector); }
  function $$(selector, scope) { return Array.prototype.slice.call((scope || doc).querySelectorAll(selector)); }

  /* ---------- Appearance: follow system unless the operator saved a preference ---------- */
  var THEME_KEY = 'studio_theme_v2';
  var themeBtn = $('#themeToggle');
  var themeLabel = $('#themeLabel');
  var mqDark = window.matchMedia('(prefers-color-scheme: dark)');
  function currentTheme() {
    var saved = root.dataset.theme;
    if (saved === 'dark' || saved === 'light') return saved;
    return mqDark.matches ? 'dark' : 'light';
  }
  function paintTheme() {
    var dark = currentTheme() === 'dark';
    if (themeLabel) themeLabel.textContent = dark ? '深色模式' : '浅色模式';
    if (themeBtn) {
      themeBtn.setAttribute('aria-pressed', dark ? 'true' : 'false');
      themeBtn.title = '当前：' + (dark ? '深色' : '浅色') + ' · 点击切换到' + (dark ? '浅色' : '深色');
    }
  }
  paintTheme();
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      root.dataset.theme = currentTheme() === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem(THEME_KEY, root.dataset.theme); } catch (e) {}
      paintTheme();
    });
  }
  if (mqDark.addEventListener) mqDark.addEventListener('change', paintTheme);

  /* ---------- Segmented controls: one travelling highlight per group ---------- */
  var segGroups = $$('.mode-switch');
  function ensureSegThumb(group) {
    var thumb = group.querySelector(':scope > .seg-thumb');
    if (!thumb) {
      thumb = doc.createElement('span');
      thumb.className = 'seg-thumb';
      thumb.setAttribute('aria-hidden', 'true');
      group.prepend(thumb);
    }
    return thumb;
  }
  function paintSeg(group) {
    var thumb = ensureSegThumb(group);
    var active = group.querySelector('button[aria-selected="true"], button[aria-pressed="true"]');
    if (!active || !group.getClientRects().length || !active.getClientRects().length) {
      thumb.style.opacity = '0';
      return;
    }
    var gr = group.getBoundingClientRect();
    var ar = active.getBoundingClientRect();
    if (!ar.width) { thumb.style.opacity = '0'; return; }
    thumb.style.opacity = '1';
    thumb.style.left = (ar.left - gr.left + group.scrollLeft) + 'px';
    thumb.style.top = (ar.top - gr.top + group.scrollTop) + 'px';
    thumb.style.width = ar.width + 'px';
    thumb.style.height = ar.height + 'px';
  }
  segGroups.forEach(function (group) {
    ensureSegThumb(group);
    new MutationObserver(function () {
      requestAnimationFrame(function () { paintSeg(group); });
    }).observe(group, { subtree: true, attributes: true, attributeFilter: ['aria-pressed', 'aria-selected', 'hidden'] });
    if (window.ResizeObserver) new ResizeObserver(function () { paintSeg(group); }).observe(group);
    requestAnimationFrame(function () { paintSeg(group); });
  });
  function paintAllSegs() { segGroups.forEach(paintSeg); }
  window.addEventListener('resize', paintAllSegs, { passive: true });
  window.addEventListener('load', paintAllSegs);

  /* ---------- Breadcrumb, folio and in-page editorial index ---------- */
  var crumbTitle = $('#crumbTitle');
  var crumbMode = $('#crumbMode');
  var folio = $('#mastheadFolio');
  var onpage = $('#onpageNav');
  var onpageLinks = [];
  var visibleSheets = [];
  var onpageSig = '';
  var onpageInk = null;
  var pinnedSheet = '';
  var pinnedTimer = 0;
  var workspaceIds = ['tabBtnKrea', 'tabBtnGem', 'tabBtnH3', 'tabBtnAudio', 'tabBtnFiles'];

  function activePanel() {
    var panels = ['paneKrea', 'paneGem', 'paneH3', 'paneAudio', 'paneFiles'];
    for (var i = 0; i < panels.length; i++) {
      var panel = doc.getElementById(panels[i]);
      if (panel && !panel.hidden) return panel;
    }
    return null;
  }
  function sheetName(section) {
    var heading = section.querySelector('.block-head h2, h2');
    if (!heading) return '';
    var copy = heading.cloneNode(true);
    $$('.num, svg', copy).forEach(function (node) { node.remove(); });
    return copy.textContent.replace(/\s+/g, ' ').trim();
  }
  function blankLabel(button) {
    var copy = button.cloneNode(true);
    $$('small, svg', copy).forEach(function (node) { node.remove(); });
    return copy.textContent.replace(/\s+/g, ' ').trim();
  }
  function updateCrumb() {
    var titleEl = $('#pageTitle');
    if (crumbTitle && titleEl) crumbTitle.textContent = (titleEl.textContent || '').trim();
    if (crumbMode) {
      var active = $$('.mode-switch button[aria-pressed="true"], .mode-switch button[aria-selected="true"]').filter(function (button) {
        return button.getClientRects().length > 0 && !button.closest('.studio-nav');
      })[0];
      if (active) crumbMode.textContent = blankLabel(active) || '工作台';
      else {
        var panel = activePanel();
        var firstSheet = panel ? $$('section.sheet', panel).filter(function (sheet) { return sheet.getClientRects().length > 0; })[0] : null;
        crumbMode.textContent = (firstSheet && sheetName(firstSheet)) || '工作台';
      }
    }
    if (folio) {
      var index = workspaceIds.findIndex(function (id) {
        var button = doc.getElementById(id);
        return button && button.getAttribute('aria-selected') === 'true';
      });
      var value = '0' + (index < 0 ? 1 : index + 1);
      if (folio.textContent !== value) folio.textContent = value;
    }
  }
  function paintInk() {
    if (!onpageInk || !onpage || onpage.hidden) return;
    var current = onpage.querySelector('a[aria-current="true"]') || onpageLinks[0];
    if (!current) return;
    onpageInk.style.left = current.offsetLeft + 'px';
    onpageInk.style.width = current.offsetWidth + 'px';
  }
  function focusChip(anchor) {
    if (!anchor || !anchor.parentNode) return;
    var track = anchor.parentNode;
    var left = anchor.offsetLeft;
    if (left < track.scrollLeft + 8 || left + anchor.offsetWidth > track.scrollLeft + track.clientWidth - 8) {
      track.scrollTo({ left: Math.max(0, left - 24), behavior: reduce.matches ? 'auto' : 'smooth' });
    }
  }
  function setActiveOnpage(anchor) {
    onpageLinks.forEach(function (link) {
      if (link === anchor) link.setAttribute('aria-current', 'true'); else link.removeAttribute('aria-current');
    });
    paintInk();
    focusChip(anchor);
  }
  function updateActiveSheet() {
    if (!visibleSheets.length) return;
    if (pinnedSheet) {
      for (var p = 0; p < onpageLinks.length; p++) {
        if (onpageLinks[p].dataset.sheet === pinnedSheet) {
          if (onpageLinks[p].getAttribute('aria-current') !== 'true') setActiveOnpage(onpageLinks[p]);
          return;
        }
      }
      pinnedSheet = '';
    }
    var probe = Math.min(190, window.innerHeight * 0.34);
    var current = null;
    var bestTop = -Infinity;
    for (var i = 0; i < visibleSheets.length; i++) {
      var top = visibleSheets[i].getBoundingClientRect().top;
      if (top <= probe && top > bestTop + 2) { current = visibleSheets[i]; bestTop = top; }
    }
    if (!current) current = visibleSheets[0];
    var anchor = onpageLinks[visibleSheets.indexOf(current)];
    if (anchor && anchor.getAttribute('aria-current') !== 'true') setActiveOnpage(anchor);
  }
  function buildOnpage() {
    var panel = activePanel();
    if (!onpage) return;
    if (!panel) {
      if (!onpage.hidden) onpage.hidden = true;
      if (onpage.childNodes.length) onpage.textContent = '';
      onpageLinks = []; visibleSheets = []; onpageSig = ''; return;
    }
    var allSheets = $$('section.sheet', panel);
    allSheets.forEach(function (section, index) {
      if (!section.id || /^sheet-/.test(section.id)) section.id = 'sheet-' + panel.id + '-' + index;
    });
    var sheets = allSheets.filter(function (section) {
      return section.getClientRects().length > 0 && !section.closest('dialog') && !!sheetName(section);
    });
    if (sheets.length < 2) {
      if (!onpage.hidden) onpage.hidden = true;
      if (onpage.childNodes.length) onpage.textContent = '';
      onpageLinks = []; visibleSheets = []; onpageSig = ''; return;
    }
    var sig = panel.id + '|' + sheets.map(function (sheet) { return sheet.id + ':' + sheetName(sheet); }).join('|');
    if (sig !== onpageSig) {
      onpageSig = sig;
      onpage.textContent = '';
      var label = doc.createElement('span');
      label.className = 'onpage-label';
      label.textContent = '本页';
      var track = doc.createElement('div');
      track.className = 'onpage-track';
      onpageInk = doc.createElement('span');
      onpageInk.className = 'onpage-ink';
      onpageInk.setAttribute('aria-hidden', 'true');
      track.appendChild(onpageInk);
      sheets.forEach(function (sheet) {
        var anchor = doc.createElement('a');
        anchor.href = '#' + sheet.id;
        anchor.dataset.sheet = sheet.id;
        var index = doc.createElement('span');
        index.className = 'onpage-idx';
        index.textContent = String(sheets.indexOf(sheet) + 1).padStart(2, '0');
        anchor.appendChild(index);
        anchor.appendChild(doc.createTextNode(sheetName(sheet)));
        anchor.addEventListener('click', function (event) {
          event.preventDefault();
          var target = doc.getElementById(sheet.id);
          if (!target) return;
          target.scrollIntoView({ behavior: reduce.matches ? 'auto' : 'smooth', block: 'start' });
          pinnedSheet = sheet.id;
          clearTimeout(pinnedTimer);
          pinnedTimer = setTimeout(function () { pinnedSheet = ''; updateActiveSheet(); }, 2000);
          setActiveOnpage(anchor);
          if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
          target.focus({ preventScroll: true });
        });
        track.appendChild(anchor);
      });
      onpage.appendChild(label);
      onpage.appendChild(track);
      onpage.hidden = false;
      onpageLinks = $$('a', track);
    }
    visibleSheets = sheets;
    updateActiveSheet();
    requestAnimationFrame(paintInk);
  }
  var ticking = false;
  window.addEventListener('scroll', function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () { ticking = false; updateActiveSheet(); });
  }, { passive: true });
  ['wheel', 'touchstart', 'mousedown'].forEach(function (eventName) {
    window.addEventListener(eventName, function (event) {
      if (event.target && event.target.closest && event.target.closest('#onpageNav')) return;
      if (pinnedSheet) { clearTimeout(pinnedTimer); pinnedSheet = ''; }
    }, { passive: true, capture: true });
  });
  window.addEventListener('resize', function () { requestAnimationFrame(paintInk); }, { passive: true });

  var syncQueued = false;
  function scheduleSync() {
    if (syncQueued) return;
    syncQueued = true;
    requestAnimationFrame(function () {
      syncQueued = false;
      updateCrumb();
      paintAllSegs();
      buildOnpage();
    });
  }
  new MutationObserver(function (records) {
    var relevant = records.some(function (record) {
      var target = record.target;
      return !(target && target.closest && target.closest('#onpageNav, .seg-thumb, dialog, .toast'));
    });
    if (relevant) scheduleSync();
  }).observe(doc.body, { subtree: true, attributes: true, attributeFilter: ['hidden', 'aria-pressed', 'aria-selected'] });
  var titleNode = $('#pageTitle');
  if (titleNode) new MutationObserver(scheduleSync).observe(titleNode, { childList: true, characterData: true, subtree: true });
  ['click', 'keyup', 'hashchange', 'popstate', 'toggle'].forEach(function (eventName) {
    doc.addEventListener(eventName, scheduleSync, true);
  });

  /* ---------- Prompt boxes grow with content ---------- */
  function autoGrow(area) {
    area.style.height = 'auto';
    var min = parseFloat(getComputedStyle(area).minHeight) || 150;
    var need = Math.max(min, area.scrollHeight + 2);
    area.style.height = Math.min(need, 560) + 'px';
    area.style.overflowY = need > 560 ? 'auto' : 'hidden';
  }
  var growAreas = $$('#genPrompt, #h3Prompt, #gemPrompt, #audioText').filter(function (element) { return element && element.tagName === 'TEXTAREA'; });
  growAreas.forEach(function (area) {
    area.classList.add('auto-grow');
    area.addEventListener('input', function () { autoGrow(area); });
    area.addEventListener('focus', function () { autoGrow(area); });
    if (area.form) area.form.addEventListener('reset', function () { setTimeout(function () { autoGrow(area); }, 0); });
  });
  function growAll() { growAreas.forEach(autoGrow); }
  window.addEventListener('resize', growAll, { passive: true });
  window.addEventListener('load', growAll);
  setTimeout(growAll, 60);
  setTimeout(growAll, 400);

  /* ---------- Shared media preview: one dialog for images and H3 videos ---------- */
  var mediaPreview = doc.getElementById('mediaPreview');
  var previewImage = doc.getElementById('mediaPreviewImage');
  var previewVideo = doc.getElementById('mediaPreviewVideo');
  var previewTitle = doc.getElementById('mediaPreviewTitle');
  var previewDownload = doc.getElementById('mediaPreviewDownload');
  var previewInfo = doc.getElementById('mediaPreviewInfo');
  var lastPreviewTrigger = null;
  function stopPreviewVideo() {
    if (!previewVideo) return;
    previewVideo.pause();
    previewVideo.removeAttribute('src');
    previewVideo.load();
    previewVideo.hidden = true;
  }
  function openMediaPreview(kind, src, name, downloadUrl) {
    if (!mediaPreview || !previewImage || !previewVideo) { window.open(src, '_blank', 'noopener'); return; }
    lastPreviewTrigger = doc.activeElement;
    stopPreviewVideo();
    previewImage.hidden = true;
    previewImage.removeAttribute('src');
    if (kind === 'video') {
      previewVideo.hidden = false;
      previewVideo.src = src;
      var playing = previewVideo.play();
      if (playing && playing.catch) playing.catch(function () {});
      if (previewTitle) previewTitle.textContent = name || '视频预览';
      if (previewInfo) previewInfo.textContent = 'MINIMAX-H3 视频 · 可播放原片与分拍版，点击下载保存 MP4';
    } else {
      previewImage.hidden = false;
      previewImage.src = src;
      previewImage.alt = name || '图片预览';
      if (previewTitle) previewTitle.textContent = name || '图片预览';
      if (previewInfo) previewInfo.textContent = '完整原图预览 · 点击右上角按钮可下载原文件';
    }
    if (previewDownload) {
      previewDownload.href = downloadUrl || src;
      previewDownload.download = name || '';
    }
    if (typeof mediaPreview.showModal === 'function') mediaPreview.showModal();
    else window.open(src, '_blank', 'noopener');
  }
  window.openMediaPreview = openMediaPreview;
  if (mediaPreview) {
    mediaPreview.addEventListener('close', function () {
      stopPreviewVideo();
      if (previewImage) previewImage.removeAttribute('src');
      if (lastPreviewTrigger && lastPreviewTrigger.focus) lastPreviewTrigger.focus({ preventScroll: true });
    });
  }
  doc.addEventListener('click', function (event) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    var anchor = event.target.closest ? event.target.closest('.gal-item > a[href], #sampleGrid a[href]') : null;
    if (!anchor) return;
    var image = anchor.querySelector('img');
    if (!image) return;
    event.preventDefault();
    event.stopPropagation();
    openMediaPreview('image', anchor.href, image.alt || '', anchor.href);
  }, true);

  /* ---------- All dialogs return keyboard focus to their launcher ---------- */
  var dialogTriggers = typeof WeakMap === 'function' ? new WeakMap() : null;
  if (typeof HTMLDialogElement !== 'undefined' && HTMLDialogElement.prototype.showModal && dialogTriggers) {
    var nativeShowModal = HTMLDialogElement.prototype.showModal;
    HTMLDialogElement.prototype.showModal = function () {
      var active = doc.activeElement;
      if (active && active !== doc.body && !this.contains(active)) dialogTriggers.set(this, active);
      return nativeShowModal.apply(this, arguments);
    };
    $$('dialog').forEach(function (dlg) {
      if (dlg.id === 'mediaPreview') return;
      dlg.addEventListener('close', function () {
        var launcher = dialogTriggers.get(dlg);
        dialogTriggers.delete(dlg);
        if (launcher && launcher.isConnected && typeof launcher.focus === 'function' && launcher.getClientRects().length) {
          launcher.focus({ preventScroll: true });
        }
      });
    });
  }

  /* ---------- First-paint skeletons prevent empty-layout jumps ---------- */
  function addSkeletons() {
    [['#thumbGrid', 4], ['#sampleGrid', 3], ['#outputList', 2], ['#mgrImgGallery', 3], ['#gemFileImages', 3]].forEach(function (item) {
      var container = $(item[0]);
      if (!container || container.children.length) return;
      var rowMode = item[0] === '#outputList';
      var fragment = doc.createDocumentFragment();
      for (var i = 0; i < item[1]; i++) {
        var card = doc.createElement('div');
        card.className = 'skel-card' + (rowMode ? ' skel-row' : '');
        card.setAttribute('aria-hidden', 'true');
        card.innerHTML = '<i class="skel-bone skel-img"></i><i class="skel-bone skel-line"></i><i class="skel-bone skel-line short"></i>';
        fragment.appendChild(card);
      }
      container.appendChild(fragment);
      var observer = new MutationObserver(function () {
        if (container.querySelector(':scope > :not(.skel-card)')) {
          observer.disconnect();
          $$(':scope > .skel-card', container).forEach(function (node) { node.remove(); });
        }
      });
      observer.observe(container, { childList: true });
      setTimeout(function () {
        observer.disconnect();
        $$(':scope > .skel-card', container).forEach(function (node) { node.remove(); });
      }, 8000);
    });
  }
  addSkeletons();

  /* ---------- Toast feedback restarts cleanly ---------- */
  if (typeof window.showToast === 'function') {
    var originalToast = window.showToast;
    window.showToast = function (message) {
      var toast = doc.getElementById('toast');
      if (toast) { toast.classList.remove('show'); void toast.offsetWidth; }
      return originalToast.apply(this, arguments);
    };
  }

  /* ---------- Keyboard shortcuts ---------- */
  doc.addEventListener('keydown', function (event) {
    if (event.defaultPrevented) return;
    if (event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
      if (/^[1-9]$/.test(event.key) && Number(event.key) <= workspaceIds.length) {
        var target = doc.getElementById(workspaceIds[Number(event.key) - 1]);
        if (target) { event.preventDefault(); target.click(); target.focus({ preventScroll: true }); }
      }
      return;
    }
    var typing = event.target && (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA' || event.target.tagName === 'SELECT' || event.target.isContentEditable);
    if (event.key === '?' && !event.ctrlKey && !event.metaKey && !event.altKey && !typing && !doc.querySelector('dialog[open]')) {
      var help = doc.getElementById('help');
      if (help && help.showModal) { event.preventDefault(); help.showModal(); }
    }
  });

  scheduleSync();
  setTimeout(scheduleSync, 120);
  setTimeout(function () { scheduleSync(); paintAllSegs(); growAll(); }, 600);
  window.addEventListener('load', function () { scheduleSync(); paintAllSegs(); paintInk(); });
})();
