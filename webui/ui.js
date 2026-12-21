/* =====================================================================
   出图工作台 · 交互润色层（仅表现层，不触碰接口与数据）
   ---------------------------------------------------------------------
   Lucian UX/UI Prompt elements adapted here (MIT License (c) 2026 Seokwoooo):
   #417 Collapsible sidebar · #416 Tabs · #242 Category chip bar that follows scroll
   #432 File upload · #433 Checkbox/radio/switch · #452 AI prompt box
   #439 Skeleton card · #440 First-run empty state · #435 Toast notifications
   #436 Delete confirmation · #075 Upload progress panel · #083 Queue bar → progress
   #091 Offline message queue · #273 Detail side panel · #061 Thumbnail-to-lightbox zoom
   #447 Day–night dark mode toggle · #044 FAQ accordion · #178 Bulk selection dock
   #438 Loading→done button
   Source: https://lucianlabs.dev/uxui-prompt/
   ===================================================================== */
(function () {
  'use strict';
  var doc = document;
  var root = doc.documentElement;
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');
  function $(sel, ctx) { return (ctx || doc).querySelector(sel); }
  function $$(sel, ctx) { return Array.prototype.slice.call((ctx || doc).querySelectorAll(sel)); }
  function isTyping(el) {
    if (!el) return false;
    var tag = el.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
  }

  /* ---------- Theme toggle — #447 Day–night dark mode toggle ---------- */
  var THEME_KEY = 'studio_theme_v2';
  var themeBtn = $('#themeToggle');
  var themeLabel = $('#themeLabel');
  var mqDark = window.matchMedia('(prefers-color-scheme: dark)');
  function currentTheme() {
    var t = root.dataset.theme;
    if (t === 'dark' || t === 'light') return t;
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
      var next = currentTheme() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
      paintTheme();
    });
  }
  if (mqDark.addEventListener) mqDark.addEventListener('change', paintTheme);

  /* ---------- Collapsible studio rail — #417 Collapsible sidebar ---------- */
  var studio = $('#studio');
  var railToggle = $('#railToggle');
  var railNav = $('.rail-nav');
  if (railNav) railNav.id = 'railNav';
  if (railToggle) railToggle.setAttribute('aria-controls', 'railNav');
  var RAIL_KEY = 'studio_rail_v2';
  function setRail(collapsed, save) {
    if (!studio) return;
    studio.classList.toggle('rail-collapsed', collapsed);
    if (railToggle) {
      railToggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      railToggle.setAttribute('aria-label', collapsed ? '展开导航栏' : '收起导航栏');
    }
    if (save) { try { localStorage.setItem(RAIL_KEY, collapsed ? 'collapsed' : 'expanded'); } catch (e) {} }
  }
  var savedRail = null;
  try { savedRail = localStorage.getItem(RAIL_KEY); } catch (e) {}
  if (savedRail === 'collapsed') setRail(true, false);
  else if (savedRail !== 'expanded' && window.innerWidth > 920 && window.innerWidth < 1180) setRail(true, false);
  if (railToggle) {
    railToggle.addEventListener('click', function () {
      setRail(!studio.classList.contains('rail-collapsed'), true);
    });
  }

  /* ---------- Segmented mode switches — #416 Tabs ---------- */
  var segGroups = $$('.mode-switch');
  function ensureSegThumb(group) {
    var th = group.querySelector(':scope > .seg-thumb');
    if (!th) {
      th = doc.createElement('span');
      th.className = 'seg-thumb';
      th.setAttribute('aria-hidden', 'true');
      group.prepend(th);
    }
    return th;
  }
  function paintSeg(group) {
    var th = ensureSegThumb(group);
    var active = group.querySelector('button[aria-pressed="true"]');
    if (!active || !group.getClientRects().length || !active.getClientRects().length) {
      th.style.opacity = '0';
      return;
    }
    var gr = group.getBoundingClientRect();
    var ar = active.getBoundingClientRect();
    if (!ar.width) { th.style.opacity = '0'; return; }
    th.style.opacity = '1';
    th.style.left = (ar.left - gr.left + group.scrollLeft) + 'px';
    th.style.top = (ar.top - gr.top + group.scrollTop) + 'px';
    th.style.width = ar.width + 'px';
    th.style.height = ar.height + 'px';
  }
  segGroups.forEach(function (group) {
    ensureSegThumb(group);
    var mo = new MutationObserver(function () {
      requestAnimationFrame(function () { paintSeg(group); });
    });
    mo.observe(group, { subtree: true, attributes: true, attributeFilter: ['aria-pressed', 'hidden'] });
    if (window.ResizeObserver) new ResizeObserver(function () { paintSeg(group); }).observe(group);
    requestAnimationFrame(function () { paintSeg(group); });
    group.addEventListener('transitionend', function (e) {
      if (e.target === group && e.propertyName === 'width') paintSeg(group);
    });
  });
  function paintAllSegs() { segGroups.forEach(paintSeg); }
  window.addEventListener('resize', paintAllSegs, { passive: true });
  window.addEventListener('load', paintAllSegs);

  /* ---------- Breadcrumb + sticky on-page index — #242 Category chip bar ---------- */
  var crumbTitle = $('#crumbTitle');
  var crumbMode = $('#crumbMode');
  var onpage = $('#onpageNav');
  var onpageLinks = [];
  var visibleSheets = [];
  var onpageSig = '';
  var onpageInk = null;
  var pinnedSheet = '';
  var pinnedTimer = 0;

  function activePanel() {
    var panels = ['paneKrea', 'paneGem', 'paneH3', 'paneFiles'];
    for (var i = 0; i < panels.length; i++) {
      var p = doc.getElementById(panels[i]);
      if (p && !p.hidden) return p;
    }
    return null;
  }
  function sheetName(sec) {
    var h = sec.querySelector('.block-head h2, h2');
    if (!h) return '';
    var c = h.cloneNode(true);
    $$('.num, svg', c).forEach(function (n) { n.remove(); });
    return c.textContent.replace(/\s+/g, ' ').trim();
  }
  function blankLabel(btn) {
    var c = btn.cloneNode(true);
    $$('small, svg', c).forEach(function (n) { n.remove(); });
    return c.textContent.replace(/\s+/g, ' ').trim();
  }
  function updateCrumb() {
    var titleEl = $('#pageTitle');
    if (crumbTitle && titleEl) crumbTitle.textContent = (titleEl.textContent || '').trim();
    if (crumbMode) {
      var active = $$('.mode-switch button[aria-pressed="true"]').filter(function (b) { return b.getClientRects().length > 0; })[0];
      if (active) {
        crumbMode.textContent = blankLabel(active) || '工作台';
      } else {
        var panel = activePanel();
        var firstSheet = panel ? $$('section.sheet', panel).filter(function (s) { return s.getClientRects().length > 0; })[0] : null;
        crumbMode.textContent = (firstSheet && sheetName(firstSheet)) || '工作台';
      }
    }
  }
  function paintInk() {
    if (!onpageInk || !onpage || onpage.hidden) return;
    var cur = onpage.querySelector('a[aria-current="true"]') || onpageLinks[0];
    if (!cur) return;
    onpageInk.style.left = cur.offsetLeft + 'px';
    onpageInk.style.width = cur.offsetWidth + 'px';
  }
  function focusChip(a) {
    if (!a || !a.parentNode) return;
    var track = a.parentNode;
    var left = a.offsetLeft;
    if (left < track.scrollLeft + 8 || left + a.offsetWidth > track.scrollLeft + track.clientWidth - 8) {
      track.scrollTo({ left: Math.max(0, left - 24), behavior: reduce.matches ? 'auto' : 'smooth' });
    }
  }
  function setActiveOnpage(a) {
    onpageLinks.forEach(function (l) {
      if (l === a) l.setAttribute('aria-current', 'true'); else l.removeAttribute('aria-current');
    });
    paintInk();
    focusChip(a);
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
    var cur = null;
    var bestTop = -Infinity;
    for (var i = 0; i < visibleSheets.length; i++) {
      var top = visibleSheets[i].getBoundingClientRect().top;
      if (top <= probe && top > bestTop + 2) { cur = visibleSheets[i]; bestTop = top; }
    }
    if (!cur) cur = visibleSheets[0];
    var a = onpageLinks[visibleSheets.indexOf(cur)];
    if (a && a.getAttribute('aria-current') !== 'true') setActiveOnpage(a);
  }
  function buildOnpage() {
    var panel = activePanel();
    if (!onpage) return;
    if (!panel) {
      if (!onpage.hidden) onpage.hidden = true;
      if (onpage.childNodes.length) onpage.textContent = '';
      onpageLinks = []; visibleSheets = []; onpageSig = ''; return;
    }
    // Give every sheet a stable unique id before filtering visibility. paneKrea and
    // paneFiles contain several switchable sub-panels, so using the visible index
    // reused the same id across hidden/visible panels.
    var allSheets = $$('section.sheet', panel);
    allSheets.forEach(function (sec, index) {
      if (!sec.id || /^sheet-/.test(sec.id)) sec.id = 'sheet-' + panel.id + '-' + index;
    });
    var sheets = allSheets.filter(function (sec) {
      return sec.getClientRects().length > 0 && !sec.closest('dialog') && !!sheetName(sec);
    });
    if (sheets.length < 2) {
      if (!onpage.hidden) onpage.hidden = true;
      if (onpage.childNodes.length) onpage.textContent = '';
      onpageLinks = []; visibleSheets = []; onpageSig = ''; return;
    }
    var sig = panel.id + '|' + sheets.map(function (s) { return s.id + ':' + sheetName(s); }).join('|');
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
      sheets.forEach(function (sec, i) {
        var a = doc.createElement('a');
        a.href = '#' + sec.id;
        a.dataset.sheet = sec.id;
        var idx = doc.createElement('span');
        idx.className = 'onpage-idx';
        idx.textContent = String(i + 1).padStart(2, '0');
        a.appendChild(idx);
        a.appendChild(doc.createTextNode(sheetName(sec)));
        a.addEventListener('click', function (ev) {
          ev.preventDefault();
          var target = doc.getElementById(sec.id);
          if (!target) return;
          target.scrollIntoView({ behavior: reduce.matches ? 'auto' : 'smooth', block: 'start' });
          pinnedSheet = sec.id;
          clearTimeout(pinnedTimer);
          pinnedTimer = setTimeout(function () { pinnedSheet = ''; updateActiveSheet(); }, 2000);
          setActiveOnpage(a);
          if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
          target.focus({ preventScroll: true });
        });
        track.appendChild(a);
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
  ['wheel', 'touchstart', 'mousedown'].forEach(function (ev) {
    window.addEventListener(ev, function (e) {
      if (e.target && e.target.closest && e.target.closest('#onpageNav')) return;
      if (pinnedSheet) { clearTimeout(pinnedTimer); pinnedSheet = ''; }
    }, { passive: true, capture: true });
  });
  window.addEventListener('resize', function () { requestAnimationFrame(paintInk); }, { passive: true });
  function updateRailHeight() {
    var h = 0;
    var railEl = $('#rail');
    if (railEl && window.innerWidth <= 920) h = railEl.offsetHeight;
    root.style.setProperty('--rail-h', h + 'px');
  }
  window.addEventListener('resize', updateRailHeight, { passive: true });
  if (window.ResizeObserver) { var railEl = $('#rail'); if (railEl) new ResizeObserver(updateRailHeight).observe(railEl); }

  var syncQueued = false;
  function scheduleSync() {
    if (syncQueued) return;
    syncQueued = true;
    requestAnimationFrame(function () {
      syncQueued = false;
      updateCrumb();
      paintAllSegs();
      buildOnpage();
      updateRailHeight();
    });
  }
  var bodyObserver = new MutationObserver(function (records) {
    var relevant = records.some(function (m) {
      var t = m.target;
      return !(t && t.closest && t.closest('#onpageNav, .seg-thumb, dialog.lightbox'));
    });
    if (relevant) scheduleSync();
  });
  bodyObserver.observe(doc.body, { subtree: true, attributes: true, attributeFilter: ['hidden', 'aria-pressed', 'aria-selected'] });
  var titleNode = $('#pageTitle');
  if (titleNode) new MutationObserver(scheduleSync).observe(titleNode, { childList: true, characterData: true, subtree: true });
  ['click', 'keyup', 'hashchange', 'popstate', 'toggle'].forEach(function (ev) {
    doc.addEventListener(ev, scheduleSync, true);
  });

  /* ---------- Prompt boxes auto-grow — #452 AI prompt box ---------- */
  function autoGrow(ta) {
    ta.style.height = 'auto';
    var min = parseFloat(getComputedStyle(ta).minHeight) || 150;
    ta.style.height = Math.min(Math.max(min, ta.scrollHeight + 2), 520) + 'px';
  }
  var growAreas = $$('#genPrompt, #h3Prompt, #gemPrompt').filter(function (el) { return el && el.tagName === 'TEXTAREA'; });
  growAreas.forEach(function (ta) {
    ta.classList.add('auto-grow');
    ta.addEventListener('input', function () { autoGrow(ta); });
    ta.addEventListener('focus', function () { autoGrow(ta); });
    if (ta.form) ta.form.addEventListener('reset', function () { setTimeout(function () { autoGrow(ta); }, 0); });
  });
  function growAll() { growAreas.forEach(autoGrow); }
  window.addEventListener('resize', growAll, { passive: true });
  window.addEventListener('load', growAll);
  setTimeout(growAll, 60);
  setTimeout(growAll, 400);

  /* ---------- Shared media preview — #061 thumbnail-to-preview for images & H3 videos ---------- */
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
  doc.addEventListener('click', function (e) {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    var a = e.target.closest ? e.target.closest('.gal-item > a[href], #sampleGrid a[href]') : null;
    if (!a) return;
    var img = a.querySelector('img');
    if (!img) return;
    e.preventDefault();
    e.stopPropagation();
    openMediaPreview('image', a.href, img.alt || '', a.href);
  }, true);

  /* Native <dialog> restores focus to the opener. When help is opened from the "?" shortcut
     the opener is <body>, so explicitly return focus to the guide button for keyboard users. */
  var guideDialog = doc.getElementById('help');
  var guideButton = Array.prototype.find.call(doc.querySelectorAll('.rail-tool'), function (btn) {
    return (btn.textContent || '').indexOf('新手指南') !== -1;
  });
  if (guideDialog && guideButton) {
    guideDialog.addEventListener('close', function () { guideButton.focus({ preventScroll: true }); });
  }

  /* ---------- First-load skeleton placeholders — #439 Skeleton card ---------- */
  function addSkeletons() {
    var plan = [['#thumbGrid', 4], ['#sampleGrid', 3], ['#outputList', 2], ['#mgrImgGallery', 3], ['#gemFileImages', 3]];
    plan.forEach(function (item) {
      var el = $(item[0]);
      if (!el || el.children.length) return;
      var rowMode = item[0] === '#outputList';
      var frag = doc.createDocumentFragment();
      for (var i = 0; i < item[1]; i++) {
        var d = doc.createElement('div');
        d.className = 'skel-card' + (rowMode ? ' skel-row' : '');
        d.setAttribute('aria-hidden', 'true');
        d.innerHTML = '<i class="skel-bone skel-img"></i><i class="skel-bone skel-line"></i><i class="skel-bone skel-line short"></i>';
        frag.appendChild(d);
      }
      el.appendChild(frag);
      var mo = new MutationObserver(function () {
        if (el.querySelector(':scope > :not(.skel-card)')) {
          mo.disconnect();
          $$(':scope > .skel-card', el).forEach(function (n) { n.remove(); });
        }
      });
      mo.observe(el, { childList: true });
      setTimeout(function () {
        mo.disconnect();
        $$(':scope > .skel-card', el).forEach(function (n) { n.remove(); });
      }, 8000);
    });
  }
  addSkeletons();

  /* ---------- Toast timer restart — #435 Toast notifications ---------- */
  if (typeof window.showToast === 'function') {
    var originalToast = window.showToast;
    window.showToast = function (msg) {
      var el = doc.getElementById('toast');
      if (el) { el.classList.remove('show'); void el.offsetWidth; }
      return originalToast.apply(this, arguments);
    };
  }

  /* ---------- Keyboard shortcuts ---------- */
  doc.addEventListener('keydown', function (e) {
    if (e.defaultPrevented) return;
    if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
      if (e.key === '1' || e.key === '2' || e.key === '3' || e.key === '4') {
        var id = ['tabBtnKrea', 'tabBtnGem', 'tabBtnH3', 'tabBtnFiles'][Number(e.key) - 1];
        var btn = doc.getElementById(id);
        if (btn) { e.preventDefault(); btn.click(); btn.focus({ preventScroll: true }); }
        return;
      }
      if (e.key.toLowerCase() === 'b') {
        e.preventDefault();
        if (railToggle && railToggle.getClientRects().length) railToggle.click();
        return;
      }
    }
    if (e.key === '?' && !e.ctrlKey && !e.metaKey && !e.altKey && !isTyping(doc.activeElement) && !doc.querySelector('dialog[open]')) {
      var help = doc.getElementById('help');
      if (help && help.showModal) { e.preventDefault(); help.showModal(); }
    }
  });

  /* ---------- Initial paint ---------- */
  scheduleSync();
  setTimeout(scheduleSync, 120);
  setTimeout(function () { scheduleSync(); paintAllSegs(); growAll(); }, 600);
  window.addEventListener('load', function () { scheduleSync(); paintAllSegs(); paintInk(); });
})();
