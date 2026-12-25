(function () {
  'use strict';

  var state = {
    batches: [],
    currentId: null,
    current: null,
    selectedGid: null,
    detail: null,
    detailGid: null,
    detailSig: '',
    settings: null,
    pollBusy: false,
    uploadBusy: false,
    toastTimer: null,
    optionsDirty: false,
    compareDiffOnly: false,
    audioStopAt: 0,
    proofStopAt: 0,
    clipCache: {},
    docOutput: null,
    docEngine: ''
  };

  function $(sel) { return document.querySelector(sel); }
  function byId(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
    });
  }

  async function desktopApiRequest(url, opt) {
    opt = opt || {};
    var method = String(opt.method || 'GET').toUpperCase();
    var body = null;
    if (opt.body != null) {
      if (typeof opt.body === 'string') body = opt.body;
      else throw new Error('桌面版不支持上传；请用“选择文件夹”。');
    }
    var r = await window.pywebview.api.http_request(method, url, body);
    if (r.status >= 400) {
      var msg = r.status + ' ' + (r.status === 500 ? 'Server Error' : 'Error');
      try {
        var j = JSON.parse(r.text || '{}');
        if (j && j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
      } catch (e) {}
      throw new Error(msg);
    }
    var ct = r.contentType || '';
    if (ct.indexOf('application/json') >= 0) return JSON.parse(r.text || 'null');
    return r.text;
  }

  async function api(url, opt) {
    if (window.__DESKTOP__ && window.pywebview && window.pywebview.api) return await desktopApiRequest(url, opt);
    var res = await fetch(url, opt || {});
    if (!res.ok) {
      var msg = res.status + ' ' + res.statusText;
      try {
        var j = await res.json();
        if (j && j.detail) msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
      } catch (e) {}
      throw new Error(msg);
    }
    var ct = res.headers.get('content-type') || '';
    if (ct.indexOf('application/json') >= 0) return await res.json();
    return await res.text();
  }

  function jsonPost(url, body) {
    return api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  }

  function toast(msg, sticky) {
    var el = byId('toast');
    el.textContent = msg;
    el.hidden = false;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    if (!sticky) state.toastTimer = setTimeout(function () { el.hidden = true; }, 3600);
  }

  function fmtDur(sec) {
    sec = Math.max(0, Math.round(Number(sec) || 0));
    var h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
    var mm = String(m).padStart(2, '0'), ss = String(s).padStart(2, '0');
    return (h ? h + ':' : '') + mm + ':' + ss;
  }

  function fmtSize(n) {
    n = Number(n) || 0;
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
    if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1) + ' MB';
    return (n / 1024 / 1024 / 1024).toFixed(2) + ' GB';
  }

  function fmtDate(s) {
    if (!s) return '';
    var d = new Date(s);
    if (isNaN(d.getTime())) return s;
    return d.toLocaleString('zh-CN', {month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'});
  }

  var STATUS_LABEL = {
    uploading: '上传中', queued_scan: '等待扫描', scanning: '扫描去重中', ready: '已扫描，待处理',
    queued: '排队中', processing: '处理中', done: '已完成', partial: '部分完成，待继续', failed: '失败', ended: '已结束'
  };
  var PHASE_LABEL = {
    init: '准备中', scan: '扫描文件夹', probe: '读取元数据', dedupe: '内容去重', ready: '扫描完成',
    prep: '预处理音频', 'asr:whisper': 'Whisper 识别', 'asr:qwen3': 'Qwen3-ASR 识别',
    consensus: '双 ASR 共识', translate: '翻译字幕', chickenrice_compare: '字幕校对 · 海南鸡饭直译对比', summary: '故事总结',
    interrupted: '上次处理被中断', done: '全部完成', partial: '部分完成', ended: '已结束', needs_key: '等待 API Key'
  };
  var ENGINE_LABEL = {qwen3: 'Qwen3-ASR 1.7B', whisper: 'Whisper large-v3'};
  var STAGE_LABEL = {prep: '准备', consensus: '共识', translate: '翻译', chickenrice_compare: '直译对比', summary: '总结'};

  function engineLabel(id) { return id ? (ENGINE_LABEL[id] || id) : ''; }

  function setEngineLabelMap(models) {
    var m = {qwen3: 'Qwen3-ASR 1.7B', whisper: 'Whisper large-v3'};
    (models || []).forEach(function (x) { if (x && x.id) m[x.id] = x.label || x.id; });
    ENGINE_LABEL = m;
  }

  function phaseLabel(phase) {
    if (!phase) return '';
    if (phase.indexOf('asr:') === 0) return engineLabel(phase.slice(4)) + ' 识别';
    return PHASE_LABEL[phase] || phase;
  }
  var CHANNEL_LABEL = {
    mono: '单声道', same: '左右声道一致', only_left: '仅左声道有声', only_right: '仅右声道有声',
    different: '左右声道差异较大', partial: '左右声道部分相关', multichannel: '多声道', silent: '近乎无声', unknown: '无法判断'
  };
  var OUTPUT_LABEL = {
    'original.srt': '原文字幕 SRT', 'translated.srt': '中文翻译 SRT', 'bilingual.srt': '双语 SRT',
    'story.md': '故事总结 MD', 'story.json': '故事 JSON', 'translation_qa.json': '翻译 QA',
    'consensus.json': '共识明细 JSON', 'conflicts.json': '冲突清单 JSON', 'prep.json': '预处理记录',
    'translation.json': '译文 JSON', 'translation_compare.json': '字幕校对对照 JSON',
    'asr_whisper.json': 'Whisper 原始结果', 'asr_qwen3.json': 'Qwen3 原始结果'
  };
  var OUTPUT_ORDER = ['original.srt', 'translated.srt', 'bilingual.srt', 'story.md', 'story.json',
    'translation_qa.json', 'consensus.json', 'conflicts.json', 'translation.json', 'prep.json',
    'asr_whisper.json', 'asr_qwen3.json'];

  function asrEngineFromName(name) {
    var m = /^asr_(.+)\.json$/.exec(name || '');
    return m ? m[1] : '';
  }

  function outputNameLabel(name) {
    if (OUTPUT_LABEL[name]) return OUTPUT_LABEL[name];
    var eid = asrEngineFromName(name);
    if (eid) return engineLabel(eid) + ' 原始结果';
    return name;
  }

  function statusBadge(status) {
    return '<span class="status-badge status-' + esc(status) + '">' + esc(STATUS_LABEL[status] || status || '未知') + '</span>';
  }

  function progressPercent(b) {
    if (b.status === 'done') return 100;
    var p = b.progress || {};
    if (Number(p.total) > 0) return Math.max(2, Math.min(99, Math.round(Number(p.done) / Number(p.total) * 100)));
    return 0;
  }

  function stageChips(g) {
    var st = g.stages || {};
    var names = ['prep'];
    Object.keys(st).filter(function (k) { return k.indexOf('asr:') === 0; }).sort().forEach(function (k) { names.push(k); });
    ['consensus', 'translate', 'chickenrice_compare', 'summary'].forEach(function (k) { if (k in st) names.push(k); });
    var html = '<div class="stage">';
    for (var i = 0; i < names.length; i++) {
      var n = names[i];
      var label = n.indexOf('asr:') === 0 ? engineLabel(n.slice(4)) : (STAGE_LABEL[n] || n);
      var cls = st[n] === 'done' ? 'ok' : (st[n] === 'skipped' ? 'skip' : ((g.status === 'failed') ? 'err' : ''));
      html += '<span class="' + cls + '">' + esc(label) + '</span>';
    }
    html += '</div>';
    return html;
  }

  function groupCardHtml(g, active) {
    var rep = g.representative || {};
    var tags = '<span class="tag">' + esc(fmtDur(rep.duration)) + '</span>';
    if (rep.channels) tags += '<span class="tag">' + esc(rep.channels) + 'ch</span>';
    if (g.duplicate_links && g.duplicate_links.length) tags += '<span class="tag green">合并 ' + g.duplicate_links.length + ' 个重复</span>';
    if (g.conflict_count) tags += '<span class="tag orange">待确认 ' + g.conflict_count + '</span>';
    if (g.agreement_rate != null) tags += '<span class="tag">一致率 ' + Math.round(Number(g.agreement_rate) * 100) + '%</span>';
    if (g.status === 'failed') tags += '<span class="tag red">失败</span>';
    var title = g.title || rep.rel || g.id;
    return '<div class="group-card' + (active ? ' active' : '') + '" data-gid="' + esc(g.id) + '">' +
      '<div class="gc-title">' + esc(title) + '</div>' +
      '<div class="gc-path">' + esc(rep.rel || '') + '</div>' +
      '<div class="gc-tags">' + tags + '</div>' + stageChips(g) +
      '<label class="gc-skip" title="勾选后，点击「继续处理」时这一次不重新生成这一篇的故事总结（只对本次生效）">' +
      '<input type="checkbox" data-skip-summary-gid="' + esc(g.id) + '"' + (g.skip_summary ? ' checked' : '') + '> 本次跳过总结</label>' +
      '</div>';
  }

  function renderBatchList() {
    var el = byId('batchList');
    if (!state.batches.length) {
      el.innerHTML = '<div class="empty">还没有批次。把文件夹拖进上面的区域，或者点「选择文件夹」。</div>';
      byId('batchCount').textContent = '';
      return;
    }
    byId('batchCount').textContent = state.batches.length + ' 个批次';
    var html = '';
    for (var i = 0; i < state.batches.length; i++) {
      var b = state.batches[i];
      var st = b.stats || {};
      var pct = progressPercent(b);
      var active = b.id === state.currentId;
      html += '<div class="batch-card' + (active ? ' active' : '') + '" data-batch-id="' + esc(b.id) + '">' +
        '<div><div class="bc-name">' + esc(b.name || '未命名批次') + '</div>' +
        '<div class="bc-meta">' + esc(fmtDate(b.created_at)) + ' · ' +
        (st.files != null ? ('文件 ' + st.files + ' → 唯一 ' + (st.unique || 0)) : '等待扫描') + '</div></div>' +
        '<div class="bc-right">' + statusBadge(b.status) +
        '<div class="bc-progress">' + esc(phaseLabel((b.progress || {}).phase)) +
        '<div class="mini-bar"><i style="width:' + pct + '%"></i></div></div></div></div>';
    }
    el.innerHTML = html;
  }

  async function loadBatches() {
    var r = await api('/api/batches');
    state.batches = r.batches || [];
    renderBatchList();
  }

  function renderBatchHeader() {
    var b = state.current;
    if (!b) return;
    byId('batchTitle').textContent = b.name || '未命名批次';
    byId('batchMeta').textContent = (b.source || '') + ' · 创建于 ' + (b.created_at || '');
    byId('phaseText').textContent = phaseLabel((b.progress || {}).phase) || '准备中';
    var p = b.progress || {};
    byId('phaseCount').textContent = p.total ? (p.done + ' / ' + p.total) : '';
    byId('phaseMessage').textContent = p.message || '';
    byId('progressFill').style.width = progressPercent(b) + '%';
    var notice = byId('noticeBox'), err = byId('errorBox');
    var legacyRepair = !!b.mixed_compare_legacy;
    var noticeText = b.notice || '';
    if (legacyRepair) {
      var repairTip = '检测到旧版把日文原文字幕与海南鸡饭 v2 的中文直译直接逐字比对，结果被全部标成“待确认冲突”。请点“重新生成校对结果”：会跳过原文级冲突比对，原文采用正常 ASR 的日文原文字幕，海南鸡饭 v2 的输出改在“字幕校对”里按两侧原文/翻译卡片对照。';
      noticeText = noticeText ? (noticeText + ' ' + repairTip) : repairTip;
    }
    if (noticeText) { notice.textContent = noticeText; notice.hidden = false; } else notice.hidden = true;
    if (b.error) { err.textContent = b.error; err.hidden = false; } else err.hidden = true;
    var s = b.stats || {};
    var stats = [
      ['files', '文件'], ['unique', '唯一音频'], ['duplicates_removed', '去掉重复'],
      ['done', '已完成'], ['failed', '失败'], ['conflicts', '待确认冲突']
    ];
    var html = '';
    for (var i = 0; i < stats.length; i++) {
      html += '<div class="stat"><strong>' + esc(s[stats[i][0]] == null ? 0 : s[stats[i][0]]) + '</strong><span>' + stats[i][1] + '</span></div>';
    }
    byId('batchStats').innerHTML = html;

    var btn = byId('btnProcess');
    var running = !!b.running || ['uploading', 'queued_scan', 'scanning', 'queued', 'processing'].indexOf(b.status) >= 0;
    btn.disabled = running || (b.status === 'done' && !legacyRepair) || !b.groups || !b.groups.length;
    if (running) btn.textContent = '处理中…';
    else if (legacyRepair) btn.textContent = '重新生成校对结果';
    else if (b.status === 'done') btn.textContent = '已完成';
    else if (b.status === 'ready') btn.textContent = '开始处理';
    else btn.textContent = '继续处理';
    var stopBtn = byId('btnStop');
    if (stopBtn) { stopBtn.hidden = !running; stopBtn.disabled = !running; }
    var rescanBtn = byId('btnRescan');
    if (rescanBtn) { rescanBtn.hidden = running || !(b.status === 'failed' && (!b.groups || !b.groups.length)); }
    var endBtn = byId('btnEnd');
    if (endBtn) { endBtn.hidden = !(running || b.status === 'partial' || b.status === 'failed'); }
    byId('groupCount').textContent = '(' + ((b.groups || []).length) + ')';
    fillBatchOptions(b, running);
    renderBatchApplyButtons(b);
  }

  function renderBatchApplyButtons(b) {
    var el = byId('batchApplyAsrButtons');
    if (!el) return;
    var ids = [];
    (b.groups || []).forEach(function (g) {
      Object.keys(g.stages || {}).forEach(function (k) {
        if (k.indexOf('asr:') === 0) { var id = k.slice(4); if (ids.indexOf(id) < 0) ids.push(id); }
      });
    });
    if (!ids.length) { el.innerHTML = '<span class="muted small">ASR 完成后可在这里一键应用某个 ASR 的整批字幕。</span>'; return; }
    var html = '';
    ids.forEach(function (id) {
      html += '<button class="btn small" type="button" data-batch-apply-engine="' + esc(id) + '">整批应用 ' + esc(engineLabel(id)) + ' 字幕</button>';
    });
    var hasCmp = (b.groups || []).some(function (g) { return (g.stages || {}).chickenrice_compare === 'done'; });
    if (hasCmp) {
      html += '<button class="btn small" type="button" data-batch-proof-apply="translated">整批一键采用左侧译文</button>';
      html += '<button class="btn small" type="button" data-batch-proof-apply="chickenrice">整批一键采用右侧直译</button>';
    }
    el.innerHTML = html;
  }

  function fillBatchOptions(b, running) {
    var o = b.options || {};
    if (!state.optionsDirty) {
      byId('optAsrCount').value = String(o.asr_count || 2);
      byId('optCompare').checked = !!o.asr_compare;
      byId('optTranslationProvider').value = o.translation_provider || 'deepseek';
      byId('optDoSummary').checked = o.do_summary !== false;
      byId('optSummaryProvider').value = o.summary_provider || 'deepseek';
    }
    var locked = !!running || !b.groups || !b.groups.length;
    var ids = ['optAsrCount', 'optCompare', 'optTranslationProvider', 'optDoSummary', 'optSummaryProvider', 'btnApplyOptions'];
    for (var i = 0; i < ids.length; i++) byId(ids[i]).disabled = locked;
    if (!locked) {
      byId('optCompare').disabled = byId('optAsrCount').value === '1';
      if (byId('optDoSummary').checked === false) byId('optSummaryProvider').disabled = true;
    }
  }

  function readBatchOptionsUi() {
    var count = Number(byId('optAsrCount').value) === 1 ? 1 : 2;
    return {
      asr_count: count,
      asr_compare: count === 2 ? !!byId('optCompare').checked : false,
      translation_provider: byId('optTranslationProvider').value,
      do_summary: !!byId('optDoSummary').checked,
      summary_provider: byId('optSummaryProvider').value
    };
  }

  async function applyBatchOptions() {
    if (!state.currentId) return;
    try {
      byId('btnApplyOptions').disabled = true;
      var r = await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/options', readBatchOptionsUi());
      state.optionsDirty = false;
      toast(r.changed ? '选项已更新，正在重新处理受影响的阶段…' : '选项没有变化，继续处理');
      await refreshCurrent();
      await api('/api/batches/' + encodeURIComponent(state.currentId) + '/process', {method: 'POST'});
      await loadBatches();
      await refreshCurrent();
    } catch (e) {
      toast('应用选项失败：' + e.message);
      var btn = byId('btnApplyOptions'); if (btn) btn.disabled = false;
    }
  }

  function renderGroupList() {
    var el = byId('groupList');
    var b = state.current;
    if (!b) { el.innerHTML = ''; return; }
    var gs = b.groups || [];
    if (!gs.length) { el.innerHTML = '<div class="empty">还没有唯一音频。</div>'; return; }
    var html = '';
    for (var i = 0; i < gs.length; i++) html += groupCardHtml(gs[i], gs[i].id === state.selectedGid);
    el.innerHTML = html;
  }

  function groupById(gid) {
    if (!state.current) return null;
    var gs = state.current.groups || [];
    for (var i = 0; i < gs.length; i++) if (gs[i].id === gid) return gs[i];
    return null;
  }

  function gSig(g) {
    if (!g) return '';
    return JSON.stringify([g.status, g.stages || {}, g.conflict_count || 0, g.agreement_rate,
      g.title || '', g.error || '', g.channel ? 1 : 0]);
  }

  function channelHtml(g) {
    var c = g.channel;
    if (!c) return '<div class="hint">还没有做预处理。完成后这里会显示声道分析。</div>';
    var kind = CHANNEL_LABEL[c.kind] || c.kind || '未知';
    var stats = c.stats || {};
    var nums = '';
    if (stats.rms_left != null) {
      nums = '<div class="channel-numbers">左 RMS ' + esc(stats.rms_left) + ' · 右 RMS ' + esc(stats.rms_right) +
        ' · 左右相关度 ' + esc(stats.corr) + '</div>';
    }
    return '<div class="channel-box"><strong>声道分析：' + esc(kind) + '</strong><div>' + esc(c.advice || '') + '</div>' + nums + '</div>';
  }

  function storyHtml(story) {
    if (!story) return '<div class="hint">完成翻译后会在这里生成故事总结。</div>';
    var h = '<div class="story">';
    if (story.title) h += '<div class="story-title">' + esc(story.title) + '</div>';
    if (story.logline) h += '<div class="logline">' + esc(story.logline) + '</div>';
    h += '<div class="synopsis">' + esc(story.synopsis || '') + '</div>';
    h += '<div class="story-cols"><div>';
    if (story.characters && story.characters.length) {
      h += '<div class="mini-h">角色</div>';
      for (var i = 0; i < story.characters.length; i++) {
        var c = story.characters[i];
        var extra = [c.role, c.description].filter(Boolean).join('，');
        h += '<div class="bullet"><b>' + esc(c.name) + '</b>' + (extra ? '：' + esc(extra) : '') + '</div>';
      }
    }
    if (story.tags && story.tags.length) {
      h += '<div class="mini-h" style="margin-top:12px">标签</div><div class="pill-list">';
      for (var j = 0; j < story.tags.length; j++) h += '<span class="tag green">' + esc(story.tags[j]) + '</span>';
      h += '</div>';
    }
    if (story.content_warnings && story.content_warnings.length) {
      h += '<div class="mini-h" style="margin-top:12px">内容提示</div>';
      for (var k = 0; k < story.content_warnings.length; k++) h += '<div class="bullet">' + esc(story.content_warnings[k]) + '</div>';
    }
    h += '</div><div>';
    if (story.plot && story.plot.length) {
      h += '<div class="mini-h">分段时间线</div>';
      for (var a = 0; a < story.plot.length; a++) {
        var it = story.plot[a];
        h += '<div class="timeline-item"><span class="tm">' + esc(it.time_label || '') + '</span><div><b>' +
          esc(it.title || '') + '</b> ' + esc(it.summary || '') + '</div></div>';
      }
    }
    if (story.highlights && story.highlights.length) {
      h += '<div class="mini-h" style="margin-top:12px">亮点</div>';
      for (var b = 0; b < story.highlights.length; b++) {
        var hi = story.highlights[b];
        h += '<div class="bullet"><span class="tm">' + esc(hi.time_label || '') + '</span> ' + esc(hi.reason || '') + '</div>';
      }
    }
    if (story.warnings && story.warnings.length) {
      h += '<div class="hint" style="margin-top:10px">已丢弃 ' + story.warnings.length + ' 条无效的时间引用（未写入档案）。</div>';
    }
    h += '</div></div></div>';
    return h;
  }

  function choiceZhHtml(zh, hasOriginal) {
    if (!hasOriginal) return '';
    zh = String(zh || '').trim();
    if (zh) return '<span class="choice-zh">中文：' + esc(zh) + '</span>';
    return '<span class="choice-zh missing">中文译文待生成</span>';
  }

  function conflictItemHtml(u, consensus) {
    var pe = consensus.primary_engine || '主 ASR';
    var se = consensus.secondary_engine || '校验 ASR';
    var kindLabel = u.kind === 'conflict' ? '冲突' : (u.kind === 'minor' ? '有差异' : (u.kind === 'secondary_only' ? '仅校验 ASR 有' : u.kind));
    var cls = u.kind === 'conflict' ? 'tag red' : 'tag orange';
    var sim = (u.similarity == null) ? '' : (Math.round(Number(u.similarity) * 100) + '%');
    var chosenPrimary = u.reviewed && u.final_source === 'primary';
    var chosenSecondary = u.reviewed && u.final_source === 'secondary';
    var ps = (u.review_start == null ? u.start : u.review_start);
    var pe = (u.review_end == null ? u.end : u.review_end);
    var h = '<div class="conflict-item' + (u.reviewed ? ' resolved' : '') + '" data-unit="' + esc(u.id) + '">';
    h += '<div class="conflict-meta"><span class="time" title="按候选文字和校验 ASR 时间校正的试听范围">' + esc(fmtTimestamp(ps)) + ' – ' + esc(fmtTimestamp(pe)) + '</span>' +
      '<span class="' + cls + '">' + esc(kindLabel) + '</span>' +
      (sim ? '<span>文本相似度 ' + esc(sim) + '</span>' : '') +
      (u.reviewed ? '<span class="tag green">已确认</span>' : '') +
      '<button type="button" class="listen-btn" data-listen-start="' + esc(ps) + '" data-listen-end="' + esc(pe) + '">▶ 试听此段</button>' + '</div>';
    h += '<div class="conflict-choices">';
    h += '<button type="button" class="choice' + (chosenPrimary ? ' chosen' : '') + (u.primary_text ? '' : ' empty-text') + '" data-resolve-choice="primary">' +
      '<span class="choice-label">主 ASR · ' + esc(ENGINE_LABEL[pe] || pe) + '</span><span class="choice-text">' +
      esc(u.primary_text || '（主 ASR 这里没有文字）') + '</span>' + choiceZhHtml(u.primary_text_zh, !!u.primary_text) + '</button>';
    h += '<button type="button" class="choice' + (chosenSecondary ? ' chosen' : '') + (u.secondary_text ? '' : ' empty-text') + '" data-resolve-choice="secondary">' +
      '<span class="choice-label">校验 ASR · ' + esc(ENGINE_LABEL[se] || se) + '</span><span class="choice-text">' +
      esc(u.secondary_text || '（校验 ASR 这里没有文字）') + '</span>' + choiceZhHtml(u.secondary_text_zh, !!u.secondary_text) + '</button></div>';
    h += '<div class="custom-row"><input class="custom-input" type="text" placeholder="或输入你确认后的文本…" value="' +
      (u.reviewed && u.final_source === 'custom' ? esc(u.final_text || '') : '') + '">' +
      '<button type="button" class="btn tiny ghost" data-resolve-choice="custom">用自定义文本</button></div>';
    if (u.reviewed) {
      var how = u.final_source === 'primary' ? ('主 ASR · ' + (ENGINE_LABEL[pe] || pe)) :
        (u.final_source === 'secondary' ? ('校验 ASR · ' + (ENGINE_LABEL[se] || se)) : (u.final_source === 'custom' ? '自定义文本' : '已忽略'));
      h += '<div class="resolved-label">已采用：' + esc(how) + ' <span>· 最终文本：' + esc(u.final_text || '（空，不写入字幕）') + '</span></div>';
    }
    h += '</div>';
    return h;
  }

  function fmtTimestamp(sec) {
    sec = Math.max(0, Number(sec) || 0);
    var m = Math.floor(sec / 60), s = Math.floor(sec % 60);
    return String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
  }

  function conflictSection(detail) {
    if (!detail || !detail.consensus) return '';
    var c = detail.consensus;
    var us = detail.conflicts || [];
    var st = c.stats || {};
    if (c.comparison_enabled === false) {
      if (c.comparison_disabled_reason === 'translate_only_peer') {
        var dirs = c.direct_translate_engines || [];
        var dirNames = dirs.map(function (e) { return ENGINE_LABEL[e] || e; }).join('、');
        var srcName = ENGINE_LABEL[c.primary_engine] || c.primary_engine;
        return '<div class="gd-block"><h3>双 ASR 校验 · 已跳过原文级冲突比对</h3><div class="hint">检测到直译模型（<b>' + esc(dirNames) + '</b>）只输出中文直译、<b>不生成原文</b>。把日文原文字幕和它的中文直译按原文逐字比较，会把每条都误判成“冲突/待检验”，所以这里<b>不再产生待确认段落，也不会再显示“校对错误”</b>。<br>原文直接采用 <b>' + esc(srcName) + '</b> 的原文字幕；' + esc(dirNames) + ' 的中文输出作为翻译候选，在下方「字幕校对 · 原文 / 翻译卡片」里与文本翻译译文并排对照（左侧 ' + esc(srcName) + '：上面原文卡片 + 下面翻译卡片；右侧 ' + esc(dirNames) + '：上面提示“此模型不生成原文”，下面为它的中文输出）。</div></div>';
      }
      return '<div class="gd-block"><h3>双 ASR 校验</h3><div class="hint">本批次未开启 ASR 对比：原文直接采用主 ASR（' +
        esc(ENGINE_LABEL[c.primary_engine] || c.primary_engine) + '）的文本，没有待确认段落。' +
        (c.available_engines && c.available_engines.length > 1 ? '（两次 ASR 的结果都已保存）' : '') + '</div></div>';
    }
    var h = '<div class="gd-block"><div class="conflict-headline"><h3>双 ASR 校验 · 待确认段落</h3>' +
      '<span class="legend">主 ' + esc(ENGINE_LABEL[c.primary_engine] || c.primary_engine) + ' · 校验 ' +
      esc(ENGINE_LABEL[c.secondary_engine] || c.secondary_engine || '无') + '</span></div>' +
      '<div class="hint">共 ' + esc(st.total || 0) + ' 段：' + esc(st.agree || 0) + ' 段一致，' +
      esc(st.auto_accepted || 0) + ' 段小差异 / 副 ASR 独有片段已自动采用主 ASR（不再逐条询问），现在只需确认 ' +
      esc(st.unresolved == null ? us.length : st.unresolved) + ' 段高疑点冲突（相似度低于 ' +
      esc(st.review_threshold == null ? 0.5 : st.review_threshold) + '）。' +
      '下方每个候选都有中文译文可对照（原文在上面，中文在下面）。选一个版本或输入你自己的文本；保存后请点“继续处理”重新翻译与总结。</div>';
    if (!us.length) {
      h += '<div class="hint" style="margin-top:8px">没有需要人工确认的高疑点冲突。</div></div>';
      return h;
    }
    h += '<div class="conflict-bulk"><span class="mini-h">一键应用整份 ASR 字幕：</span>' +
      '<button type="button" class="btn tiny" data-apply-engine="' + esc(c.primary_engine) + '">主 ASR · ' + esc(ENGINE_LABEL[c.primary_engine] || c.primary_engine) + '</button>' +
      (c.secondary_engine ? '<button type="button" class="btn tiny" data-apply-engine="' + esc(c.secondary_engine) + '">校验 ASR · ' + esc(ENGINE_LABEL[c.secondary_engine] || c.secondary_engine) + '</button>' : '') +
      '<span class="muted small">会覆盖本组已有冲突选择，并继续翻译、保存字幕</span></div>';
    var audioUrl = '/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/audio';
    var desktopAudio = !!window.__DESKTOP__;
    h += '<div class="conflict-audio"><div class="mini-h">' +
      (desktopAudio ? '审阅播放器 · 点任意冲突的“▶ 试听此段”截取该段（含前后少量缓冲）' : '审阅播放器 · 点任意冲突的“▶ 试听此段”跳到对应时间') + '</div>' +
      '<audio id="conflictAudio" controls preload="' + (desktopAudio ? 'none' : 'metadata') + '"' + (desktopAudio ? '' : ' src="' + esc(audioUrl) + '"') + '></audio>' +
      '<div id="conflictAudioStatus" class="hint">' + (desktopAudio ? '桌面版直接从本机音频截取这一小段，不走 HTTP 接口。' : '会在该段结尾自动暂停；也可以拖动播放器进度条自己听。') + '</div></div>';
    h += '<div class="conflict-list">';
    for (var i = 0; i < us.length; i++) h += conflictItemHtml(us[i], c);
    h += '</div></div>';
    return h;
  }

  async function playConflictRange(start, end, unitId) {
    var a = byId('conflictAudio');
    if (!a) { toast('没有找到审阅播放器，请刷新页面。'); return; }
    var st = byId('conflictAudioStatus');
    if (window.__DESKTOP__) {
      var key = state.currentId + '|' + state.selectedGid + '|' + (unitId || '');
      state.clipCache = state.clipCache || {};
      var clip = state.clipCache[key];
      try {
        if (!clip) {
          if (st) st.textContent = '正在从原音频截取这一段…';
          clip = await window.pywebview.api.conflict_audio_clip(state.currentId, state.selectedGid, unitId || '');
          if (!clip || !clip.ok) throw new Error((clip && clip.error) || '截取失败');
          state.clipCache[key] = clip;
        }
        state.audioStopAt = 0;
        a.src = clip.dataUrl;
        if (st) st.textContent = '正在试听 ' + fmtTimestamp(clip.start) + ' – ' + fmtTimestamp(clip.end) + '（含前后少量缓冲）';
        try { a.currentTime = 0; } catch (e) {}
        var pr = a.play();
        if (pr && pr.catch) pr.catch(function (err) { toast('播放失败：' + err.message); });
      } catch (err) {
        if (st) st.textContent = '无法载入这一段：' + err.message;
        toast('载入音频片段失败：' + err.message);
      }
      return;
    }
    state.audioStopAt = Number(end) || 0;
    if (st) st.textContent = '正在试听 ' + fmtTimestamp(start) + ' – ' + fmtTimestamp(end) + '（到段尾自动暂停）';
    var go = function () {
      try { a.currentTime = Number(start) || 0; } catch (e) {}
      var p = a.play();
      if (p && p.catch) p.catch(function (err) { toast('播放失败：' + err.message); });
    };
    if (a.readyState >= 1) go();
    else { a.addEventListener('loadedmetadata', go, {once: true}); a.load(); }
  }

  function outputLinks(detail) {
    var outs = detail.outputs || [];
    if (!outs.length) return '<div class="hint">还没有输出文件。</div>';
    var map = {};
    for (var i = 0; i < outs.length; i++) map[outs[i].name] = outs[i];
    var names = OUTPUT_ORDER.filter(function (n) { return !!map[n]; });
    for (var j = 0; j < outs.length; j++) if (names.indexOf(outs[j].name) < 0) names.push(outs[j].name);
    var h = '<div class="output-links">';
    for (var k = 0; k < names.length; k++) {
      var o = map[names[k]];
      var important = ['original.srt', 'translated.srt', 'story.md'].indexOf(o.name) >= 0;
      h += '<a class="out-link' + (important ? ' primary' : '') + '" href="' + esc(o.url) + '" data-output="' + esc(o.name) + '">' +
        esc(outputNameLabel(o.name)) + ' <small>' + fmtSize(o.size) + '</small></a>';
    }
    h += '</div>';
    return h;
  }


  function closeDocModal() {
    byId('docModal').hidden = true;
    state.docOutput = null;
    state.docEngine = '';
  }

  function docProseHtml(text) {
    text = String(text || '').trim();
    if (!text) return '<p class="muted">（没有文本）</p>';
    var parts = text.replace(/([。！？!?])\s*/g, '$1\n').split(/\n+/);
    var out = '';
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i].trim();
      while (p.length > 800) { out += '<p>' + esc(p.slice(0, 800)) + '</p>'; p = p.slice(800); }
      if (p) out += '<p>' + esc(p) + '</p>';
    }
    return out || '<p class="muted">（没有文本）</p>';
  }

  function docStat(label, value) {
    return '<span class="doc-stat"><small>' + esc(label) + '</small><b>' + esc(value == null ? '' : value) + '</b></span>';
  }

  function renderAsrDocument(name, data) {
    var isQ = data && data.backend === 'qwen3';
    var items = (isQ ? data.items : data.segments) || [];
    var eid = asrEngineFromName(name) || (data && data.backend) || '';
    var title = (engineLabel(eid) || (isQ ? 'Qwen3-ASR' : 'Whisper')) + ' · 识别结果';
    var h = '<div class="doc-stats">' +
      docStat('语种', data.language || '—') + docStat('文本段', items.length) +
      docStat('耗时', data.elapsed == null ? '—' : (data.elapsed + ' 秒')) +
      docStat('时间戳', isQ ? (data.used_aligner ? 'ForcedAligner' : '段级') : '段级') + '</div>';
    h += '<h3 class="doc-h">识别全文</h3><div class="doc-prose">' + docProseHtml(data.text) + '</div>';
    if (items.length) {
      h += '<details class="doc-details"><summary>带时间戳明细 · ' + items.length + ' 条</summary><div class="doc-lines">';
      var lim = Math.min(items.length, 2500);
      for (var i = 0; i < lim; i++) {
        var it = items[i] || {};
        h += '<div class="doc-line"><span class="doc-t">' + esc(fmtTimestamp(it.start)) + ' – ' + esc(fmtTimestamp(it.end)) +
          '</span><span>' + esc(it.text || '') + '</span></div>';
      }
      if (items.length > lim) h += '<div class="muted small">只显示前 ' + lim + ' 条；完整明细请导出 Word 查看。</div>';
      h += '</div></details>';
    }
    return {title: title, body: h, engine: eid || (isQ ? 'qwen3' : 'whisper')};
  }

  function renderOtherDocument(name, data) {
    var label = outputNameLabel(name);
    var body = '';
    if (name.slice(-5) === '.json' && typeof data === 'object') {
      body = '<pre class="doc-pre">' + esc(JSON.stringify(data, null, 2)) + '</pre>';
    } else {
      body = '<pre class="doc-pre">' + esc(String(data == null ? '' : data)) + '</pre>';
    }
    return {title: label, body: body, engine: ''};
  }

  async function openOutput(name) {
    if (!state.detail) return;
    var outs = state.detail.outputs || [];
    var o = null;
    for (var i = 0; i < outs.length; i++) if (outs[i].name === name) { o = outs[i]; break; }
    if (!o) { toast('没有这个输出文件'); return; }
    state.docOutput = o;
    state.docEngine = '';
    byId('docTitle').textContent = outputNameLabel(name);
    byId('docMeta').textContent = name + ' · ' + fmtSize(o.size) + ' · 软件内文档预览（不会跳转到浏览器）';
    byId('docToolbar').innerHTML = '';
    byId('docBody').innerHTML = '<div class="doc-loading">正在软件内加载文档…</div>';
    byId('docModal').hidden = false;
    try {
      var data = await api(o.url);
      var r = asrEngineFromName(name) ? renderAsrDocument(name, data) : renderOtherDocument(name, data);
      state.docEngine = r.engine || '';
      byId('docTitle').textContent = r.title;
      byId('docBody').innerHTML = r.body;
      var tb = '';
      if (state.docEngine) tb += '<button type="button" class="btn accent small" id="btnDocWord">⬇ 导出 Word (.docx)</button> ';
      tb += '<button type="button" class="btn ghost small" id="btnDocSave">另存原文件</button> ';
      tb += '<span class="muted small">已在软件内打开；可用“另存原文件”保存 JSON / SRT / MD。</span>';
      byId('docToolbar').innerHTML = tb;
    } catch (e) {
      byId('docBody').innerHTML = '<div class="errorbox">加载文档失败：' + esc(e.message) + '</div>';
    }
  }

  async function exportDocWord() {
    if (!state.docEngine || !state.currentId) return;
    var btn = byId('btnDocWord'); if (btn) btn.disabled = true;
    try {
      if (window.__DESKTOP__ && window.pywebview && window.pywebview.api) {
        var rr = await window.pywebview.api.save_asr_docx(state.currentId, state.selectedGid, state.docEngine);
        if (rr && rr.ok) { if (!rr.cancelled) toast('Word 已保存：' + rr.path); }
        else toast('导出 Word 失败：' + ((rr && rr.error) || '未知错误'));
      } else {
        window.location.href = '/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' +
          encodeURIComponent(state.selectedGid) + '/word/' + encodeURIComponent(state.docEngine);
        toast('Word 文档开始下载');
      }
    } catch (e) { toast('导出 Word 失败：' + e.message); }
    finally { if (btn) btn.disabled = false; }
  }

  async function saveDocOutput() {
    if (!state.docOutput || !state.currentId) return;
    var o = state.docOutput;
    try {
      if (window.__DESKTOP__ && window.pywebview && window.pywebview.api) {
        var rr = await window.pywebview.api.save_output(state.currentId, state.selectedGid, o.name);
        if (rr && rr.ok) { if (!rr.cancelled) toast('已另存：' + rr.path); }
        else toast('另存失败：' + ((rr && rr.error) || '未知错误'));
      } else {
        var a = document.createElement('a');
        a.href = o.url; a.download = o.name; document.body.appendChild(a); a.click(); a.remove();
      }
    } catch (e) { toast('另存失败：' + e.message); }
  }

  function exportedSubtitlesHtml(g) {
    var ex = g && g.exported_subtitles;
    if (!ex || !ex.files || !ex.files.length) return '<div class="hint">完成翻译后会自动写入音频所在文件夹；旧结果也可以点下面的按钮立即保存。</div>';
    var h = '<div class="hint export-ok">已写入音频所在文件夹：</div><div class="export-paths">';
    for (var i = 0; i < ex.files.length && i < 24; i++) h += '<code>' + esc(ex.files[i]) + '</code>';
    if (ex.files.length > 24) h += '<span class="muted small">… 等 ' + ex.files.length + ' 个文件</span>';
    h += '</div>';
    if (ex.errors && ex.errors.length) h += '<div class="errorbox" style="margin-top:6px">部分文件写入失败：' + esc(ex.errors.join('; ')) + '</div>';
    return h;
  }

  function proofSourceLabel(s) {
    if (s === 'translated') return '左侧文本译文';
    if (s === 'chickenrice') return '右侧海南鸡饭直译';
    if (s === 'custom') return '自定义文本';
    if (s === 'dropped') return '已丢弃（不写入字幕）';
    return '未确认';
  }

  function simTier(similarity) {
    if (similarity == null) return '';
    var n = Number(similarity);
    if (isNaN(n)) return '';
    var pct = Math.round(n * 100);
    if (pct < 20) return 'red';
    if (pct < 50) return 'yellow';
    return 'green';
  }

  function translationCompareHtml(d) {
    var cmp = d.translation_compare;
    if (!cmp || !cmp.items) return '';
    var items = cmp.items || [];
    var origLabel = cmp.original_label || (cmp.original_engine ? engineLabel(cmp.original_engine) : '');
    if (!origLabel && d.consensus && d.consensus.primary_engine) origLabel = engineLabel(d.consensus.primary_engine) || d.consensus.primary_engine;
    if (!origLabel) origLabel = 'ASR 原文字幕';
    var trLabel = cmp.translated_provider || '文本翻译';
    var crLabel = cmp.direct_model || '海南鸡饭 v2 直译';
    var h = '<div class="gd-block" id="translationCompare"><h3>字幕校对 · 原文 / 翻译卡片</h3>';
    h += '<div class="hint">左右两方各按“上面：原文卡片、下面：翻译卡片”展示：<br>' +
      '• <b>左侧 · ' + esc(origLabel) + '</b>：原文卡片 = ASR 识别的日文原文字幕；翻译卡片 = ' + esc(trLabel) + ' 的中文翻译。<br>' +
      '• <b>右侧 · ' + esc(crLabel) + '</b>：<b>此模型不生成原文</b>，上方原文卡片保留为提示；下面的翻译卡片 = 它直接输出的中文直译。<br>' +
      '⚠ 相似度配色：<20% 红（低相似度）；20%~50% 黄（疑似类似）；≥50% 绿。点「▶ 试听此段」听原音核对。' +
      '确认后直接点左侧或右侧的译文（整块可点）即可采用，也可在下方输入自定义文本或丢弃这条；会立即更新最终中文字幕，保存后请点“继续处理”重新生成故事总结。</div>';
    var st = cmp.stats || {};
    var reviewedCount = 0, unresolvedCount = 0;
    var tierCounts = {red: 0, yellow: 0, green: 0};
    for (var ri = 0; ri < items.length; ri++) {
      var rtier = simTier(items[ri].similarity);
      if (rtier) tierCounts[rtier]++;
      if (items[ri].reviewed) reviewedCount++;
      else if (rtier === 'red' || rtier === 'yellow') unresolvedCount++;
    }
    h += '<div class="proof-toolbar"><b>' + esc(items.length) + '</b> 条字幕 · <span class="tag red">红 &lt;20%</span> <b>' + esc(tierCounts.red) +
      '</b> · <span class="tag yellow">黄 20%~50% 疑似类似</span> <b>' + esc(tierCounts.yellow) +
      '</b> · <span class="tag green">绿 ≥50%</span> <b>' + esc(tierCounts.green) +
      '</b> · 已确认 <b>' + esc(reviewedCount) + '</b> 条 · 未确认低相似度 <b>' + esc(unresolvedCount) + '</b> 条 ' +
      '<label class="proof-filter"><input type="checkbox" id="chkCompareDiffOnly"' + (state.compareDiffOnly ? ' checked' : '') + '> 只看低相似度差异（红/黄）</label>' +
      ' <button type="button" class="btn tiny proof-apply-all" data-proof-apply-all="translated">一键全部采用左侧</button>' +
      ' <button type="button" class="btn tiny proof-apply-all" data-proof-apply-all="chickenrice">一键全部采用右侧</button></div>';
    var desktopProof = !!window.__DESKTOP__;
    var proofAudioUrl = '/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/audio';
    h += '<div class="proof-audio"><audio id="proofAudio" controls preload="' + (desktopProof ? 'none' : 'metadata') + '"' +
      (desktopProof ? '' : ' src="' + esc(proofAudioUrl) + '"') + '></audio>' +
      '<div id="proofAudioStatus" class="hint">' + (desktopProof ? '点任意条目的「▶ 试听此段」截取该段音频（含前后少量缓冲）。' : '点任意条目的「▶ 试听此段」跳到该段，到段尾自动暂停。') + '</div></div>';
    h += '<div class="proof-list">';
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      var sim = it.similarity == null ? '—' : (Math.round(Number(it.similarity) * 100) + '%');
      var simT = simTier(it.similarity);
      var lowSim = simT === 'red' || simT === 'yellow';
      var fs = it.final_source || '';
      var isReviewed = !!it.reviewed;
      h += '<div class="proof-card' + (simT ? ' sim-' + simT : '') + (isReviewed ? ' reviewed' : '') + '" data-id="' + esc(it.id) + '" data-diff="' + (lowSim ? '1' : '0') + '"' +
        (state.compareDiffOnly && !lowSim ? ' style="display:none"' : '') + '>' +
        '<div class="proof-head"><span class="time">' + esc(fmtTimestamp(it.start)) + ' – ' + esc(fmtTimestamp(it.end)) + '</span>' +
        '<span class="tag">#' + esc(it.id) + '</span>' +
        '<span class="tag ' + (simT || '') + '">相似度 ' + esc(sim) + (simT === 'red' ? ' · 低相似度' : (simT === 'yellow' ? ' · 疑似类似' : '')) + '</span>' +
        (isReviewed ? '<span class="tag green">已确认</span>' : '') +
        '<button type="button" class="listen-btn" data-proof-listen-id="' + esc(it.id) + '" data-proof-listen-start="' + esc(it.start) + '" data-proof-listen-end="' + esc(it.end) + '">▶ 试听此段</button></div>' +
        '<div class="proof-sides">' +
          '<div class="proof-side asr' + (fs === 'translated' ? ' chosen' : '') + '" role="button" tabindex="0" data-proof-choice="translated" data-proof-id="' + esc(it.id) + '" title="点击左侧译文采用它">' +
            '<div class="proof-side-title">' + esc(origLabel) + (fs === 'translated' ? ' <span class="tag green">已采用</span>' : '') + '</div>' +
            '<div class="proof-block original"><div class="proof-label">原文</div><div class="proof-text">' + esc(it.original || '（空）') + '</div></div>' +
            '<div class="proof-block translated"><div class="proof-label">翻译 <span class="proof-provider">' + esc(trLabel) + '</span></div><div class="proof-text">' + esc(it.translated || '（空）') + '</div></div>' +
          '</div>' +
          '<div class="proof-side chickenrice' + (fs === 'chickenrice' ? ' chosen' : '') + '" role="button" tabindex="0" data-proof-choice="chickenrice" data-proof-id="' + esc(it.id) + '" title="点击右侧海南鸡饭直译采用它">' +
            '<div class="proof-side-title">' + esc(crLabel) + (fs === 'chickenrice' ? ' <span class="tag green">已采用</span>' : '') + '</div>' +
            '<div class="proof-block original placeholder"><div class="proof-label">原文</div><div class="proof-text">此模型不生成原文（仅输出中文直译）</div></div>' +
            '<div class="proof-block translated"><div class="proof-label">翻译</div><div class="proof-text">' + esc(it.chickenrice || '（空）') + '</div></div>' +
          '</div>' +
        '</div>' +
        '<div class="proof-actions">' +
          '<input type="text" class="proof-custom-input" placeholder="或输入你确认后的中文…" value="' + esc(fs === 'custom' ? (it.final_text || '') : '') + '">' +
          '<button type="button" class="btn tiny proof-choose" data-proof-choice="custom" data-proof-id="' + esc(it.id) + '">用自定义文本</button>' +
          '<button type="button" class="btn tiny ghost" data-proof-choice="drop" data-proof-id="' + esc(it.id) + '">丢弃这条</button>' +
        '</div>' +
        (isReviewed ? '<div class="proof-final">已确认采用：' + esc(proofSourceLabel(fs)) + ' · 最终字幕：' + esc(it.final_text || '（空，不写入字幕）') + '</div>' : '') +
      '</div>';
    }
    h += '</div></div>';
    return h;
  }

  function renderGroupDetail() {
    var el = byId('groupDetail');
    // Capture in-progress edits + scroll before rebuilding, so periodic polling
    // re-renders do not wipe what the user is typing in conflict custom inputs.
    var prevCustom = {};
    var prevProofCustom = {};
    var prevScroll = el.scrollTop;
    var prevScrolls = {};
    ['proof-list', 'conflict-list'].forEach(function (cn) {
      var sn = el.querySelector('.' + cn);
      if (sn) prevScrolls[cn] = sn.scrollTop;
    });
    var prevWindowScroll = (window.scrollY || document.documentElement.scrollTop || 0);
    var focusUnit = null, selA = null, selB = null;
    var ae = document.activeElement;
    var proofFocusId = null, pselA = null, pselB = null;
    if (ae && el.contains(ae) && ae.classList && ae.classList.contains('custom-input')) {
      var pci = ae.closest('.conflict-item');
      if (pci) { focusUnit = pci.dataset.unit; selA = ae.selectionStart; selB = ae.selectionEnd; }
    }
    if (ae && el.contains(ae) && ae.classList && ae.classList.contains('proof-custom-input')) {
      var pf = ae.closest('.proof-card');
      if (pf) { proofFocusId = pf.dataset.id; pselA = ae.selectionStart; pselB = ae.selectionEnd; }
    }
    Array.prototype.forEach.call(el.querySelectorAll('.conflict-item'), function (ci) {
      var inp = ci.querySelector('.custom-input');
      if (inp) prevCustom[ci.dataset.unit] = inp.value;
    });
    Array.prototype.forEach.call(el.querySelectorAll('.proof-card'), function (pc) {
      var pinp = pc.querySelector('.proof-custom-input');
      if (pinp && pinp.value) prevProofCustom[pc.dataset.id] = pinp.value;
    });
    if (!state.detail) {
      el.innerHTML = '<div class="empty">选择左侧的音频查看字幕、冲突与故事总结。</div>';
      return;
    }
    var d = state.detail;
    var g = d.group;
    var rep = g.representative || {};
    var h = '';
    h += '<div class="gd-title">' + esc(g.title || rep.rel || g.id) + '</div>';
    h += '<div class="gd-meta">' + esc(rep.rel || '') + ' · ' + esc(fmtDur(rep.duration)) + ' · ' +
      esc(fmtSize(rep.size)) + ' · ' + esc(rep.codec || '') + ' · ' + esc(rep.channels || '?') + 'ch</div>';
    if (g.error) h += '<div class="errorbox" style="margin-top:10px">' + esc(g.error) + '</div>';

    h += '<div class="gd-block"><h3>声道与音频准备</h3>' + channelHtml(g) + '</div>';

    if (g.asr_meta && Object.keys(g.asr_meta).length) {
      h += '<div class="gd-block"><h3>两套 ASR</h3><div class="hint">';
      var keys = Object.keys(g.asr_meta);
      for (var i = 0; i < keys.length; i++) {
        var k = keys[i], m = g.asr_meta[k] || {};
        h += '<div><b>ASR' + (i + 1) + ' · ' + esc(ENGINE_LABEL[k] || k) + '</b>：模型 ' + esc(m.model || '?') +
          ' · 语种 ' + esc(m.language || '?') + ' · ' + esc(m.units == null ? '?' : m.units) + ' 段' +
          (m.elapsed != null ? ' · ' + esc(m.elapsed) + 's' : '') + '</div>';
      }
      h += '<div>ASR1 = 主 ASR；ASR2 = 校验 ASR（若运行了第二次 ASR）。它们的原始结果只留在软件内部用于校对，不再导出到音频文件夹。</div>';
      h += '</div></div>';
    }

    h += '<div class="gd-block"><h3>下载</h3>' + outputLinks(d) + '</div>';
    h += '<div class="gd-block"><h3>音频文件夹内的字幕</h3>' + exportedSubtitlesHtml(g) +
      '<div class="form-line"><button type="button" class="btn tiny ghost" id="btnExportSubtitles">保存到音频文件夹</button>' +
      '<span class="muted small">中文 &lt;同名&gt;.zh.srt 写在音频旁；原文 / 双语存到「音频目录\字幕存档\&lt;音频名&gt;\original.srt、bilingual.srt」（每个音频一个子文件夹，不同目录同名不覆盖）</span></div></div>';
    h += '<div class="gd-block"><h3>故事总结</h3>' + storyHtml(d.story) + '</div>';
    h += conflictSection(d);
    h += translationCompareHtml(d);

    if (d.translation_qa) {
      var qa = d.translation_qa;
      h += '<div class="gd-block"><h3>翻译质量检查</h3><div class="qa-box"><strong>' + esc(qa.total || 0) +
        ' 条译文</strong>，' + (qa.flagged ? ('<span style="color:#9a4a2c">' + esc(qa.flagged) + ' 条提示</span>') : '没有发现明显问题') + '。';
      if (qa.issues && qa.issues.length) {
        h += '<div class="qa-list">';
        for (var q = 0; q < Math.min(qa.issues.length, 20); q++) {
          var it = qa.issues[q];
          h += '<div>#' + esc(it.id) + ' [' + esc(it.type) + '] ' + esc(it.detail) + '</div>';
        }
        if (qa.issues.length > 20) h += '<div>… 还有 ' + (qa.issues.length - 20) + ' 条</div>';
        h += '</div>';
      }
      h += '</div></div>';
    }

    if (g.duplicate_links && g.duplicate_links.length) {
      h += '<div class="gd-block"><h3>同内容重复文件</h3><div class="hint">只对代表文件做了 ASR；以下文件共享这份结果：</div>';
      for (var z = 0; z < g.duplicate_links.length; z++) {
        var dl = g.duplicate_links[z];
        h += '<div class="bullet">' + esc(dl.rel) + ' <span class="muted">(' + esc(dl.kind || '') +
          (dl.similarity != null ? ' · ' + esc(dl.similarity) : '') + ')</span></div>';
      }
      h += '</div>';
    }
    el.innerHTML = h;
    el.scrollTop = prevScroll;
    Object.keys(prevScrolls).forEach(function (cn) {
      var sn = el.querySelector('.' + cn);
      if (sn) sn.scrollTop = prevScrolls[cn];
    });
    if ((window.scrollY || document.documentElement.scrollTop || 0) !== prevWindowScroll) {
      try { window.scrollTo({top: prevWindowScroll, left: 0, behavior: 'instant'}); }
      catch (e) { window.scrollTo(0, prevWindowScroll); }
    }
    Object.keys(prevCustom).forEach(function (u) {
      var ci = el.querySelector('.conflict-item[data-unit="' + u + '"]');
      if (!ci) return;
      var inp = ci.querySelector('.custom-input');
      if (inp && !inp.value) inp.value = prevCustom[u];
    });
    if (focusUnit) {
      var fci = el.querySelector('.conflict-item[data-unit="' + focusUnit + '"]');
      if (fci) {
        var finp = fci.querySelector('.custom-input');
        if (finp) { finp.focus(); try { finp.setSelectionRange(selA, selB); } catch (e) {} }
      }
    }
    Object.keys(prevProofCustom).forEach(function (id) {
      var pc = el.querySelector('.proof-card[data-id="' + id + '"]');
      if (!pc) return;
      var pinp = pc.querySelector('.proof-custom-input');
      if (pinp && !pinp.value) pinp.value = prevProofCustom[id];
    });
    if (proofFocusId) {
      var fpc = el.querySelector('.proof-card[data-id="' + proofFocusId + '"]');
      if (fpc) {
        var fpinp = fpc.querySelector('.proof-custom-input');
        if (fpinp) { fpinp.focus(); try { fpinp.setSelectionRange(pselA, pselB); } catch (e) {} }
      }
    }
    var pa = byId('proofAudio');
    if (pa) {
      pa.addEventListener('timeupdate', function () {
        if (state.proofStopAt && pa.currentTime >= state.proofStopAt - 0.03) {
          pa.pause();
          state.proofStopAt = 0;
          var pst = byId('proofAudioStatus');
          if (pst) pst.textContent = '本段试听结束，可以继续选择候选或再次试听。';
        }
      });
      pa.addEventListener('ended', function () {
        var pst = byId('proofAudioStatus');
        if (pst) pst.textContent = '本段试听结束，可以继续选择候选或再次试听。';
      });
    }
    var ca = byId('conflictAudio');
    if (ca) {
      ca.addEventListener('timeupdate', function () {
        if (state.audioStopAt && ca.currentTime >= state.audioStopAt - 0.03) {
          ca.pause();
          state.audioStopAt = 0;
          var st = byId('conflictAudioStatus');
          if (st) st.textContent = '本段试听结束，可以继续选择候选或再次试听。';
        }
      });
      ca.addEventListener('ended', function () {
        var st = byId('conflictAudioStatus');
        if (st) st.textContent = '本段试听结束，可以继续选择候选或再次试听。';
      });
    }
  }

  async function fetchGroupDetail(gid) {
    if (!state.currentId) return;
    var d = await api('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(gid));
    state.detail = d;
    state.detailGid = gid;
    var g = groupById(gid);
    state.detailSig = g ? gSig(g) : '';
    renderGroupDetail();
    renderGroupList();
    var logBox = document.querySelector('.logbox');
    if (logBox && logBox.open) await loadLog();
  }

  async function selectGroup(gid) {
    state.selectedGid = gid;
    state.detail = null;
    state.detailGid = null;
    state.detailSig = '';
    state.compareDiffOnly = false;
    renderGroupList();
    try { await fetchGroupDetail(gid); } catch (e) { toast('读取音频详情失败：' + e.message); }
  }

  function showBatchView() {
    byId('batchView').hidden = !state.currentId;
    if (state.currentId) renderBatchHeader();
  }

  async function selectBatch(id, scroll) {
    state.currentId = id;
    state.optionsDirty = false;
    state.selectedGid = null;
    state.detail = null;
    state.detailGid = null;
    state.detailSig = '';
    renderBatchList();
    try {
      state.current = await api('/api/batches/' + encodeURIComponent(id));
    } catch (e) {
      toast('读取批次失败：' + e.message);
      return;
    }
    showBatchView();
    renderGroupList();
    renderGroupDetail();
    var logBox = document.querySelector('.logbox');
    if (logBox) logBox.open = false;
    if (scroll) byId('batchView').scrollIntoView({behavior: 'smooth', block: 'start'});
    if (state.current.groups && state.current.groups.length) await selectGroup(state.current.groups[0].id);
    if (state.currentId) await loadLog();
  }

  async function refreshCurrent() {
    if (!state.currentId) return;
    try { state.current = await api('/api/batches/' + encodeURIComponent(state.currentId)); } catch (e) { return; }
    renderBatchHeader();
    renderGroupList();
    if (state.selectedGid) {
      var g = groupById(state.selectedGid);
      if (g && gSig(g) !== state.detailSig) {
        try { await fetchGroupDetail(state.selectedGid); } catch (e) {}
      }
    } else if (state.current.groups && state.current.groups.length) {
      await selectGroup(state.current.groups[0].id);
    }
  }

  async function loadLog() {
    if (!state.currentId) return;
    var pre = byId('batchLog');
    if (!pre) return;
    try {
      var r = await api('/api/batches/' + encodeURIComponent(state.currentId) + '/log');
      pre.textContent = r.log || '（暂无日志）';
      if (pre.parentElement && pre.parentElement.open) pre.scrollTop = pre.scrollHeight;
    } catch (e) {}
  }

  async function poll() {
    if (state.pollBusy) return;
    state.pollBusy = true;
    try {
      await loadBatches();
      if (state.currentId) await refreshCurrent();
      var logBox = document.querySelector('.logbox');
      if (logBox && logBox.open) await loadLog();
    } catch (e) {
      // polling errors are transient; don't spam the toast
    } finally {
      state.pollBusy = false;
    }
  }

  function isAudioName(name) {
    var m = String(name || '').toLowerCase().match(/\.[^.]+$/);
    if (!m) return false;
    return ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.wma', '.aiff', '.aif', '.ape', '.wv', '.mp4', '.mkv', '.m4v', '.webm'].indexOf(m[0]) >= 0;
  }

  async function uploadFileList(entriesList) {
    if (window.__DESKTOP__) { toast('桌面版请用“选择文件夹”或直接拖入文件（直接读原文件，不上传）。'); return; }
    if (state.uploadBusy) { toast('上一次上传还在进行，请稍等。'); return; }
    if (!entriesList.length) { toast('没有找到可识别的音频文件'); return; }
    state.uploadBusy = true;
    try {
      var name = '上传的音频';
      if (entriesList[0].path.indexOf('/') >= 0) name = entriesList[0].path.split('/')[0] || name;
      toast('正在创建上传批次…', true);
      var r = await jsonPost('/api/batches/create-upload', {name: name});
      state.currentId = r.id;
      await loadBatches();
      for (var i = 0; i < entriesList.length; i++) {
        var item = entriesList[i];
        toast('上传 ' + (i + 1) + '/' + entriesList.length + '：' + item.file.name, true);
        var fd = new FormData();
        fd.append('file', item.file, item.file.name);
        await api('/api/batches/' + encodeURIComponent(r.id) + '/upload?rel=' + encodeURIComponent(item.path), {method: 'POST', body: fd});
      }
      toast('上传完成，开始扫描去重…', false);
      await jsonPost('/api/batches/' + encodeURIComponent(r.id) + '/scan-uploaded', {auto_process: false});
      await loadBatches();
      await selectBatch(r.id, true);
    } catch (e) {
      toast('上传失败：' + e.message);
    } finally {
      state.uploadBusy = false;
    }
  }

  function readEntries(reader) {
    return new Promise(function (resolve, reject) {
      var all = [];
      function step() {
        reader.readEntries(function (entries) {
          if (!entries.length) { resolve(all); }
          else { all = all.concat(Array.prototype.slice.call(entries)); step(); }
        }, reject);
      }
      step();
    });
  }

  async function collectEntry(entry, prefix, out) {
    if (entry.isFile) {
      await new Promise(function (resolve) {
        entry.file(function (file) { out.push({file: file, path: prefix + file.name}); resolve(); }, function () { resolve(); });
      });
    } else if (entry.isDirectory) {
      var reader = entry.createReader();
      try {
        var children = await readEntries(reader);
        for (var i = 0; i < children.length; i++) await collectEntry(children[i], prefix + entry.name + '/', out);
      } catch (e) {}
    }
  }

  window.__desktopDropPaths = async function (paths) {
    if (!paths || !paths.length) { toast('没有收到有效的音频文件路径。'); return; }
    try {
      toast('正在按拖入的音频创建批次…', true);
      var r = await jsonPost('/api/batches/scan', {paths: paths, auto_process: false});
      await loadBatches();
      await selectBatch(r.id, true);
      toast('已识别拖入的音频并扫描。检查选项后点“开始处理”。', false);
    } catch (e) { toast('拖入处理失败：' + e.message); }
  };

  window.__desktopDropUnavailable = function () {
    toast('没有取到拖入文件的完整路径；请改用“选择音频文件”或“选择文件夹”按钮。');
  };

  async function scanByPath(path) {
    path = String(path || '').trim();
    if (!path) { toast('没有选择文件夹。'); return; }
    try {
      toast('正在创建批次并扫描…', true);
      var r = await jsonPost('/api/batches/scan', {path: path, auto_process: false});
      toast('已开始扫描与去重。扫描完后检查选项，再点“开始处理”。', false);
      await loadBatches();
      await selectBatch(r.id, true);
    } catch (e) {
      toast('扫描失败：' + e.message);
    } finally {
      state.toastTimer = setTimeout(function () { byId('toast').hidden = true; }, 3600);
    }
  }

  function fillAsrSelects(s) {
    var models = (s && s.asr_models) || [];
    if (!models.length) models = [{id: 'qwen3', label: 'Qwen3-ASR 1.7B'}, {id: 'whisper', label: 'Whisper large-v3'}];
    function opt(m) {
      // Model options show only names; VRAM suitability is judged dynamically below
      // against the GPU detected on this computer.
      return '<option value="' + esc(m.id) + '">' + esc((m.label || m.id) + (m.custom ? '（自定义）' : '')) + '</option>';
    }
    var ph = byId('setPrimary'), sh = byId('setSecondary');
    ph.innerHTML = models.map(opt).join('');
    sh.innerHTML = '<option value="">自动（另一个模型）</option>' + models.map(opt).join('');
    function _ep(id) { return String(id || '').replace(/-[0-9a-f]{6}$/, ''); }
    function _resolveEngine(want) {
      if (!want) return want;
      for (var i = 0; i < models.length; i++) { if (models[i].id === want) return want; }
      var p = _ep(want), c = models.filter(function (m) { return _ep(m.id) === p; });
      return c.length === 1 ? c[0].id : want;
    }
    var prim = _resolveEngine(s.primary_engine || (models[0] && models[0].id) || '');
    if (!models.some(function (m) { return m.id === prim; })) ph.innerHTML += '<option value="' + esc(prim) + '">' + esc(prim) + '（模型未找到）</option>';
    var secVal = _resolveEngine(s.secondary_engine || '');
    if (secVal === prim) secVal = '';
    if (secVal && !models.some(function (m) { return m.id === secVal; })) sh.innerHTML += '<option value="' + esc(secVal) + '">' + esc(secVal) + '（模型未找到）</option>';
    ph.value = prim;
    sh.value = secVal;
  }

  function updateAsrModelHint(s) {
    var models = (s && s.asr_models) || [];
    var custom = models.filter(function (m) { return m.custom; });
    var hint = byId('asrModelHint');
    if (hint) {
      if (custom.length) hint.textContent = '已自动识别 ' + custom.length + ' 个自定义模型：' + custom.map(function (m) { return m.label; }).join('、');
      else hint.textContent = '把模型放进 models 文件夹后点“重新识别模型”。';
    }
    var dir = (s && s.asr_models_dir) || '';
    var pathEl = byId('asrModelsDirPath');
    if (pathEl) pathEl.textContent = dir || '（软件 models 文件夹）';
    var dh = byId('asrModelsDirHint');
    if (dh) dh.textContent = '当前模型文件夹：' + (dir || '（软件 models 文件夹）') + ' · 共识别 ' + models.length + ' 个模型';
  }

  function updateVramHint() {
    var box = byId('asrVramHint');
    if (!box) return;
    var s = state.settings || {};
    var models = s.asr_models || [];
    var map = {};
    models.forEach(function (m) { map[m.id] = m; });
    var ids = [byId('setPrimary').value, byId('setSecondary').value].filter(function (x, i, a) { return x && a.indexOf(x) === i; });
    var vals = ids.map(function (id) {
      var mi = map[id];
      if (!mi || mi.vram_mb == null) return null;
      return { label: mi.label || id, mb: Number(mi.vram_mb), cal: !!mi.vram_calibrated };
    }).filter(function (x) { return x != null; });
    var peakItem = vals.length ? vals.reduce(function (a, b) { return a.mb >= b.mb ? a : b; }) : null;
    var peak = peakItem ? peakItem.mb : null;
    var gpu = s.asr_preflight && s.asr_preflight.gpu;
    var devMode = byId('setAsrDevice').value || 'auto';
    var h = '';
    if (gpu) {
      h += '检测到显卡：<b>' + esc(gpu.name) + '</b> · 总显存 ' + (gpu.total_mb / 1024).toFixed(1) + ' GB / 当前空闲 ' + (gpu.free_mb / 1024).toFixed(1) + ' GB。';
      if (peakItem) {
        h += ' 所选模型单次预估约 <b>' + (peak / 1024).toFixed(1) + ' GB</b>（' + esc(peakItem.label) + (peakItem.cal ? '，本机实测校准' : '，按模型大小估算') + '；主/校验 ASR 先后加载，不会同时占满）。';
      } else if (ids.length) {
        h += ' 所选模型暂无显存估算，无法自动判断是否合适。';
      }
      h += '<br>设备：' + (devMode === 'auto' ? '自动（有 CUDA 用显存，否则 CPU）' : (devMode === 'cuda' ? 'CUDA 显存（无 CUDA/显存不足会报错）' : 'CPU（人工指定，慢）')) + '。';
      if (devMode !== 'cpu') {
        var warns = [];
        if (peak != null && gpu.total_mb && peak > gpu.total_mb * 0.9) warns.push('所选模型预估约 ' + (peak / 1024).toFixed(1) + ' GB，超过本机总显存的 90%，可能显存不足（OOM）。建议换更小的模型，或把 faster-whisper / CT2 精度档设为 int8 系列。');
        if (peak != null && peak > gpu.free_mb - 512) warns.push('当前空闲显存（' + (gpu.free_mb / 1024).toFixed(1) + ' GB）小于“模型预估 ' + (peak / 1024).toFixed(1) + ' GB + 512 MB 余量”。请先关闭占显存的程序，或换更小的模型。');
        if (warns.length) h += '<div class="vram-warn">⚠ ' + esc(warns.join(' ')) + '</div>';
        else if (peak != null) h += '<div class="vram-ok">✓ 所选模型适合本机显存（预估约 ' + (peak / 1024).toFixed(1) + ' GB，当前空闲 ' + (gpu.free_mb / 1024).toFixed(1) + ' GB）。</div>';
      }
    } else {
      h = '未检测到 NVIDIA 显卡 / nvidia-smi。“自动”设备模式会用 CPU（很慢）；显式选 CUDA 会报错。无法根据显存判断模型是否合适。';
      if (devMode === 'auto' || devMode === 'cuda') h += ' 如果本机有 NVIDIA 显卡，请确认已安装显卡驱动（nvidia-smi 可用）后重新打开设置。';
    }
    if (devMode === 'cpu') {
      h += '<div class="vram-warn">⚠ 你选择了 CPU：本地 ASR 会使用系统内存（很慢），不使用显存，上面的显存是否合适判断不适用。</div>';
    }
    box.innerHTML = h;
  }

  function fillChickenriceSelect(s) {
    var sel = byId('setChickenriceModel');
    if (!sel) return;
    var ms = (s && s.chickenrice_models) || ((s && s.asr_models) || []).filter(function (m) { return m.backend === 'faster_whisper' && m.translate_capable; });
    var cur = (s && s.chickenrice_model_id) || '';
    sel.innerHTML = '<option value="">自动（第一个已发现的海南鸡饭 v2 模型）</option>' + ms.map(function (m) {
      return '<option value="' + esc(m.id) + '">' + esc(m.label || m.id) + '</option>';
    }).join('');
    sel.value = (cur && ms.some(function (m) { return m.id === cur; })) ? cur : '';
    var hint = byId('chickenriceHint');
    if (hint) {
      hint.textContent = (ms.length ? '已发现海南鸡饭 v2 本地直译模型：' + ms.map(function (m) { return m.label || m.id; }).join('、') + '。' : '未发现海南鸡饭 v2 模型（需要 models\\whisper-large-v2-translate-zh-v0.2-st-ct2，含 config.json 和 model.bin）。')
        + ' 海南鸡饭 v2 只从音频直接输出中文、不生成原文，已从“翻译方式”下拉中移除；它只用于“字幕校对”对照（或作为校验 ASR）。';
    }
  }

  function syncProviderDetails() {
    var tp = byId('setTranslationProvider').value;
    var sp = byId('setSummaryProvider').value;
    var ids = {deepseek: 'transApiDetails', custom: 'transCustomDetails', local: 'transLocalDetails'};
    Object.keys(ids).forEach(function (k) {
      var el = byId(ids[k]);
      if (el) el.open = (tp === k);
    });
    // Summary has its own API config; open only the summary provider's details.
    var sids = {deepseek: 'sumDeepseekDetails', custom: 'sumCustomDetails', local: 'sumLocalDetails'};
    Object.keys(sids).forEach(function (k) {
      var sel = byId(sids[k]);
      if (sel) sel.open = (sp === k);
    });
  }

  async function refreshModelsOnly() {
    try {
      var s = await api('/api/settings');
      state.settings = s;
      setEngineLabelMap(s.asr_models || []);
      var p = byId('setPrimary').value, q = byId('setSecondary').value;
      fillAsrSelects(s);
      var ids = (s.asr_models || []).map(function (m) { return m.id; });
      byId('setPrimary').value = ids.indexOf(p) >= 0 ? p : (s.primary_engine || ids[0] || 'qwen3');
      byId('setSecondary').value = (q === '' || ids.indexOf(q) >= 0) ? q : (s.secondary_engine || '');
      fillChickenriceSelect(s);
      updateAsrModelHint(s);
      updateVramHint();
      toast('已刷新模型列表');
    } catch (e) { toast('刷新模型失败：' + e.message); }
  }

  async function openModelsFolder() {
    try {
      var r = await jsonPost('/api/open-models-dir', {});
      if (r && r.ok) toast('已打开模型文件夹：' + (r.path || ''));
      else toast('打开模型文件夹失败');
    } catch (e) { toast('打开模型文件夹失败：' + e.message); }
  }

  function fillSettingsForm(s) {
    state.settings = s;
    setEngineLabelMap(s.asr_models || []);
    fillAsrSelects(s);
    byId('setModel').value = s.deepseek_model || '';
    byId('setBaseUrl').value = s.deepseek_base_url || '';
    byId('setLang').value = s.source_language || 'ja';
    byId('setAsrPython').value = s.asr_python || '';
    byId('setBootstrap').value = (s.asr_bootstrap_paths || []).join('\n');
    byId('setAsrDevice').value = s.asr_device || 'auto';
    byId('setFwCompute').value = s.faster_whisper_compute_type || 'auto';
    byId('setFfmpeg').value = s.ffmpeg_path || '';
    byId('setFfprobe').value = s.ffprobe_path || '';
    byId('setApiKey').value = '';
    byId('keyHint').textContent = s.deepseek_api_key_set ? ('已设置 · ' + s.deepseek_api_key_hint) : '未设置';
    byId('setAsrCount').value = String(s.asr_count || 2);
    byId('setAsrCompare').checked = s.asr_compare !== false;
    byId('setTranslationProvider').value = s.translation_provider || 'deepseek';
    byId('setChickenriceCompare').checked = s.chickenrice_compare !== false;
    byId('setDoSummary').checked = s.do_summary !== false;
    byId('setSummaryProvider').value = (s.summary_provider && s.summary_provider !== 'inherit') ? s.summary_provider : 'deepseek';
    byId('setSummaryDeepseekModel').value = s.summary_deepseek_model || '';
    byId('setSummaryDeepseekBaseUrl').value = s.summary_deepseek_base_url || '';
    byId('setSummaryDeepseekKey').value = '';
    byId('summaryDeepseekKeyHint').textContent = s.summary_deepseek_api_key_set ? ('已设置 · ' + s.summary_deepseek_api_key_hint) : '未设置';
    byId('setSummaryCustomBase').value = s.summary_custom_llm_base_url || '';
    byId('setSummaryCustomModel').value = s.summary_custom_llm_model || '';
    byId('setSummaryCustomKey').value = '';
    byId('summaryCustomKeyHint').textContent = s.summary_custom_llm_api_key_set ? ('已设置 · ' + s.summary_custom_llm_api_key_hint) : '未设置';
    byId('setSummaryLocalBase').value = s.summary_local_llm_base_url || '';
    byId('setSummaryLocalModel').value = s.summary_local_llm_model || '';
    byId('setSummaryLocalKey').value = '';
    byId('summaryLocalKeyHint').textContent = s.summary_local_llm_api_key_set ? ('已设置 · ' + s.summary_local_llm_api_key_hint) : '未设置';
    byId('setLocalBase').value = s.local_llm_base_url || '';
    byId('setLocalModel').value = s.local_llm_model || '';
    byId('setLocalKey').value = '';
    byId('localKeyHint').textContent = s.local_llm_api_key_set ? ('已设置 · ' + s.local_llm_api_key_hint) : '未设置';
    byId('setCustomBase').value = s.custom_llm_base_url || '';
    byId('setCustomModel').value = s.custom_llm_model || '';
    byId('setCustomKey').value = '';
    byId('customKeyHint').textContent = s.custom_llm_api_key_set ? ('已设置 · ' + s.custom_llm_api_key_hint) : '未设置';
    fillChickenriceSelect(s);
    var tch = byId('transCacheHint');
    if (tch) tch.textContent = '翻译缓存：' + (s.translation_cache_size || 0) + ' 句（重跑/续翻时复用，不重复花钱）';
    byId('setAsrCompare').disabled = byId('setAsrCount').value === '1';
    updateAsrModelHint(s);
    updateVramHint();
    syncProviderDetails();
  }

  async function openSettings() {
    try {
      state.settings = await api('/api/settings');
      fillSettingsForm(state.settings);
      byId('settingsModal').hidden = false;
      byId('settingsStatus').textContent = '';
    } catch (e) { toast('读取设置失败：' + e.message); }
  }

  function closeSettings() { byId('settingsModal').hidden = true; }

  async function saveSettings() {
    var prim = byId('setPrimary').value || 'qwen3';
    var secSel = byId('setSecondary').value || '';
    if (secSel && secSel === prim) { toast('主 ASR 和校验 ASR 不能选择同一个引擎。'); return; }
    var sec = secSel || (prim === 'qwen3' ? 'whisper' : 'qwen3');
    var engines = [prim];
    if (engines.indexOf(sec) < 0) engines.push(sec);
    var payload = {
      deepseek_model: byId('setModel').value.trim(),
      deepseek_base_url: byId('setBaseUrl').value.trim(),
      source_language: byId('setLang').value,
      primary_engine: prim,
      secondary_engine: secSel,
      asr_engines: engines,
      asr_python: byId('setAsrPython').value.trim(),
      asr_bootstrap_paths: byId('setBootstrap').value.split(/\r?\n/).map(function (x) { return x.trim(); }).filter(Boolean),
      custom_models_dir: '',
      asr_device: byId('setAsrDevice').value,
      faster_whisper_compute_type: byId('setFwCompute').value,
      chickenrice_model_id: byId('setChickenriceModel').value || '',
      chickenrice_compare: !!byId('setChickenriceCompare').checked,
      ffmpeg_path: byId('setFfmpeg').value.trim(),
      ffprobe_path: byId('setFfprobe').value.trim(),
      asr_count: Number(byId('setAsrCount').value) === 1 ? 1 : 2,
      asr_compare: byId('setAsrCount').value === '2' ? !!byId('setAsrCompare').checked : false,
      translation_provider: byId('setTranslationProvider').value,
      do_summary: !!byId('setDoSummary').checked,
      summary_provider: byId('setSummaryProvider').value,
      local_llm_base_url: byId('setLocalBase').value.trim(),
      local_llm_model: byId('setLocalModel').value.trim(),
      custom_llm_base_url: byId('setCustomBase').value.trim(),
      custom_llm_model: byId('setCustomModel').value.trim(),
      summary_deepseek_base_url: byId('setSummaryDeepseekBaseUrl').value.trim(),
      summary_deepseek_model: byId('setSummaryDeepseekModel').value.trim(),
      summary_custom_llm_base_url: byId('setSummaryCustomBase').value.trim(),
      summary_custom_llm_model: byId('setSummaryCustomModel').value.trim(),
      summary_local_llm_base_url: byId('setSummaryLocalBase').value.trim(),
      summary_local_llm_model: byId('setSummaryLocalModel').value.trim()
    };
    var k = byId('setApiKey').value.trim();
    if (k) payload.deepseek_api_key = k;
    var lk = byId('setLocalKey').value.trim();
    if (lk) payload.local_llm_api_key = lk;
    var ck = byId('setCustomKey').value.trim();
    if (ck) payload.custom_llm_api_key = ck;
    var sdk = byId('setSummaryDeepseekKey').value.trim();
    if (sdk) payload.summary_deepseek_api_key = sdk;
    var sck = byId('setSummaryCustomKey').value.trim();
    if (sck) payload.summary_custom_llm_api_key = sck;
    var slk = byId('setSummaryLocalKey').value.trim();
    if (slk) payload.summary_local_llm_api_key = slk;
    try {
      byId('settingsStatus').textContent = '正在保存…';
      var s = await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)});
      state.settings = s;
      setEngineLabelMap(s.asr_models || []);
      byId('settingsStatus').textContent = '已保存';
      toast('设置已保存');
      closeSettings();
      try {
        // An untouched ready batch (scanned but not started) should pick up the
        // new default workflow options just saved in Settings.
        if (state.current && state.currentId && state.current.status === 'ready'
            && !(state.current.stats && state.current.stats.done)
            && !(state.current.groups || []).some(function (g) { return g.stages && Object.keys(g.stages).length; })) {
          try {
            await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/options', {
              asr_count: s.asr_count, asr_compare: s.asr_compare,
              translation_provider: s.translation_provider, do_summary: s.do_summary,
              summary_provider: s.summary_provider
            });
          } catch (e3) {}
        }
        await loadBatches();
        if (state.currentId) await refreshCurrent();
        if (state.selectedGid) await fetchGroupDetail(state.selectedGid);
      } catch (e2) {}
    } catch (e) { byId('settingsStatus').textContent = '保存失败：' + e.message; }
  }

  async function clearKey() {
    if (!confirm('确定要清除已保存的 DeepSeek API Key 吗？')) return;
    try {
      state.settings = await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({clear_api_key: true})});
      fillSettingsForm(state.settings);
      toast('已清除 API Key');
    } catch (e) { toast('清除失败：' + e.message); }
  }

  async function clearLocalKey() {
    if (!confirm('确定要清除本地小模型的 API Key 吗？')) return;
    try {
      state.settings = await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({clear_local_api_key: true})});
      fillSettingsForm(state.settings);
      toast('已清除本地 API Key');
    } catch (e) { toast('清除失败：' + e.message); }
  }

  async function clearCustomKey() {
    if (!confirm('确定要清除已保存的第三方中转 API Key 吗？')) return;
    try {
      state.settings = await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({clear_custom_api_key: true})});
      fillSettingsForm(state.settings);
      toast('已清除第三方中转 API Key');
    } catch (e) { toast('清除失败：' + e.message); }
  }

  async function clearSummaryKey(flag, label) {
    if (!confirm('确定要清除已保存的' + label + '吗？')) return;
    try {
      var body = {}; body[flag] = true;
      state.settings = await api('/api/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
      fillSettingsForm(state.settings);
      toast('已清除' + label);
    } catch (e) { toast('清除失败：' + e.message); }
  }
  function clearSummaryDeepseekKey() { return clearSummaryKey('clear_summary_deepseek_api_key', '总结 DeepSeek API Key'); }
  function clearSummaryCustomKey() { return clearSummaryKey('clear_summary_custom_llm_api_key', '总结中转 API Key'); }
  function clearSummaryLocalKey() { return clearSummaryKey('clear_summary_local_llm_api_key', '总结本地 API Key'); }

  async function resolveConflict(unitId, choice, itemEl) {
    var text = '';
    if (choice === 'custom') {
      text = (itemEl.querySelector('.custom-input').value || '').trim();
      if (!text) { toast('请先输入自定义文本。'); return; }
    }
    try {
      await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/resolve',
        {unit_id: unitId, choice: choice, text: text});
      toast('已保存。请点击“继续处理”重新运行翻译与总结。');
      await refreshCurrent();
      await fetchGroupDetail(state.selectedGid);
      await loadBatches();
    } catch (e) { toast('保存失败：' + e.message); }
  }

  async function resolveProofChoice(itemId, choice, btnEl) {
    var text = '';
    if (choice === 'custom') {
      var card = btnEl ? btnEl.closest('.proof-card') : null;
      var inp = card ? card.querySelector('.proof-custom-input') : null;
      text = inp ? (inp.value || '').trim() : '';
      if (!text) { toast('请先输入自定义文本。'); return; }
    }
    try {
      await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/translation-compare/resolve',
        {item_id: itemId, choice: choice, text: text});
      toast('已保存译文选择，最终中文字幕已更新。请点击“继续处理”重新生成故事总结。');
      await refreshCurrent();
      await fetchGroupDetail(state.selectedGid);
    } catch (e) { toast('保存译文选择失败：' + e.message); }
  }

  async function playProofRange(itemId, start, end) {
    var a = byId('proofAudio');
    if (!a) { toast('没有找到试听播放器，请刷新页面。'); return; }
    var stt = byId('proofAudioStatus');
    var s0 = Math.max(0, (Number(start) || 0) - 0.3);
    var e0 = (Number(end) || 0) + 0.5;
    if (window.__DESKTOP__) {
      var key = 'proof|' + state.currentId + '|' + state.selectedGid + '|' + itemId;
      state.clipCache = state.clipCache || {};
      var clip = state.clipCache[key];
      try {
        if (!clip) {
          if (stt) stt.textContent = '正在从原音频截取这一段…';
          clip = await window.pywebview.api.translation_compare_audio_clip(state.currentId, state.selectedGid, itemId);
          if (!clip || !clip.ok) throw new Error((clip && clip.error) || '截取失败');
          state.clipCache[key] = clip;
        }
        state.proofStopAt = 0;
        a.src = clip.dataUrl;
        if (stt) stt.textContent = '正在试听 ' + fmtTimestamp(clip.start) + ' – ' + fmtTimestamp(clip.end) + '（含前后少量缓冲）';
        try { a.currentTime = 0; } catch (e) {}
        var pr = a.play();
        if (pr && pr.catch) pr.catch(function (err) { toast('播放失败：' + err.message); });
      } catch (err) {
        if (stt) stt.textContent = '无法载入这一段：' + err.message;
        toast('载入音频片段失败：' + err.message);
      }
      return;
    }
    state.proofStopAt = e0;
    if (stt) stt.textContent = '正在试听 ' + fmtTimestamp(s0) + ' – ' + fmtTimestamp(e0) + '（到段尾自动暂停）';
    var go = function () {
      try { a.currentTime = s0; } catch (e) {}
      var p = a.play();
      if (p && p.catch) p.catch(function (err) { toast('播放失败：' + err.message); });
    };
    if (a.readyState >= 1) go();
    else { a.addEventListener('loadedmetadata', go, {once: true}); a.load(); }
  }

  async function applyAllAsr(engine) {
    if (!state.currentId || !state.selectedGid) return;
    var label = ENGINE_LABEL[engine] || engine;
    if (!confirm('将把本组全部待确认冲突统一采用 ' + label + ' 的字幕文本（会覆盖已有选择），并重新翻译、总结。继续吗？')) return;
    try {
      await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/apply-asr', {engine: engine});
      toast('已统一应用 ' + label + ' 字幕，正在重新翻译与总结…');
      try { await api('/api/batches/' + encodeURIComponent(state.currentId) + '/process', {method: 'POST'}); }
      catch (e2) { toast('已应用字幕，但未能自动开始处理：' + e2.message); }
      await loadBatches(); await refreshCurrent(); await fetchGroupDetail(state.selectedGid);
    } catch (e) { toast('一键应用失败：' + e.message); }
  }

  async function applyAllProof(choice) {
    if (!state.currentId || !state.selectedGid) return;
    var label = choice === 'translated' ? '左侧（DeepSeek 等译文）' : '右侧（海南鸡饭直译）';
    if (!confirm('将把本组所有字幕一键采用' + label + '作为最终中文字幕（已单独选过的会被覆盖）。继续？')) return;
    try {
      var res = await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/translation-compare/apply-all', {choice: choice});
      toast('已一键采用 ' + res.filled + ' 条，最终字幕已更新。点“继续处理”重跑总结。');
      await refreshCurrent(); await fetchGroupDetail(state.selectedGid); await loadBatches();
    } catch (e) { toast('一键采用失败：' + e.message); }
  }

  async function applyAllProofBatch(choice) {
    if (!state.currentId) return;
    var label = choice === 'translated' ? '左侧（DeepSeek 等译文）' : '右侧（海南鸡饭直译）';
    if (!confirm('将把整批所有字幕校对条目一键采用' + label + '作为最终中文字幕（已单独选过的会被覆盖）。继续？')) return;
    try {
      var res = await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/translation-compare/apply-all', {choice: choice});
      toast('整批已一键采用 ' + res.filled + ' 条（' + res.groups.length + ' 组）。点“继续处理”重跑总结。');
      await loadBatches(); await refreshCurrent();
      if (state.selectedGid) await fetchGroupDetail(state.selectedGid);
    } catch (e) { toast('整批一键采用失败：' + e.message); }
  }

  async function applyBatchAsr(engine) {
    if (!state.currentId) return;
    var label = ENGINE_LABEL[engine] || engine;
    if (!confirm('将把本批所有待确认冲突统一采用 ' + label + ' 的字幕文本（会覆盖已有选择），并重新翻译、总结。继续吗？')) return;
    try {
      var res = await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/apply-asr', {engine: engine});
      toast('已把 ' + res.changed + ' 条冲突统一应用为 ' + label + '，正在重新处理…');
      try { await api('/api/batches/' + encodeURIComponent(state.currentId) + '/process', {method: 'POST'}); }
      catch (e2) { toast('已应用字幕，但未能自动开始处理：' + e2.message); }
      await loadBatches(); await refreshCurrent();
      if (state.selectedGid) await fetchGroupDetail(state.selectedGid);
    } catch (e) { toast('整批一键应用失败：' + e.message); }
  }

  async function exportGroupSubtitles() {
    if (!state.currentId || !state.selectedGid) return;
    try {
      await api('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(state.selectedGid) + '/export-subtitles', {method: 'POST'});
      toast('字幕已保存到音频所在文件夹');
      await fetchGroupDetail(state.selectedGid);
    } catch (e) { toast('保存字幕到音频文件夹失败：' + e.message); }
  }

  async function deleteBatch() {
    if (!state.currentId) return;
    if (!confirm('确定删除这个批次吗？生成的文件会一起删除。')) return;
    try {
      await api('/api/batches/' + encodeURIComponent(state.currentId), {method: 'DELETE'});
      state.currentId = null; state.current = null; state.detail = null; state.selectedGid = null;
      byId('batchView').hidden = true;
      await loadBatches();
      toast('批次已删除');
    } catch (e) { toast('删除失败：' + e.message); }
  }

  async function chooseDesktopFolder() {
    try {
      var p = await window.pywebview.api.pick_folder();
      if (!p) return;
      await scanByPath(p);
    } catch (e) { toast('无法打开文件夹选择框：' + e.message); }
  }

  function setupDesktopUi() {
    if (!window.__DESKTOP__) return;
    document.title = '读取、翻译、总结 · Audio Story Studio（桌面版）';
    var dz = byId('dropzone');
    if (dz) {
      var h = dz.querySelector('h2'); if (h) h.textContent = '拖入音频文件或文件夹';
      var ps = dz.querySelectorAll('p');
      if (ps[0]) ps[0].textContent = '单个音频、多个音频、整个文件夹都可以；拖到窗口任意位置或点按钮选择。';
      // The old desktop/browser explanatory note is intentionally removed.
      if (ps[1]) ps[1].remove();
    }
    var dirInput = byId('dirInput'); if (dirInput) dirInput.disabled = true;
  }

  function bindEvents() {
    byId('btnRefresh').addEventListener('click', async function () {
      try { await loadBatches(); if (state.currentId) await refreshCurrent(); toast('已刷新'); } catch (e) { toast('刷新失败：' + e.message); }
    });
    byId('btnSettings').addEventListener('click', openSettings);
    byId('settingsModal').addEventListener('click', function (e) {
      if (e.target && (e.target.dataset.close || e.target.closest('[data-close]'))) closeSettings();
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { closeSettings(); if (!byId('docModal').hidden) closeDocModal(); }
    });
    byId('docModal').addEventListener('click', function (e) {
      if (e.target.closest('[data-doc-close]')) { closeDocModal(); return; }
      if (e.target.closest('#btnDocWord')) { exportDocWord(); return; }
      if (e.target.closest('#btnDocSave')) { saveDocOutput(); return; }
    });
    byId('btnSaveSettings').addEventListener('click', saveSettings);
    byId('setPrimary').addEventListener('change', function () {
      if (byId('setSecondary').value === byId('setPrimary').value) byId('setSecondary').value = '';
      updateVramHint();
    });
    byId('setSecondary').addEventListener('change', updateVramHint);
    byId('setAsrDevice').addEventListener('change', updateVramHint);
    byId('setFwCompute').addEventListener('change', updateVramHint);
    byId('btnRefreshModels').addEventListener('click', refreshModelsOnly);
    byId('btnOpenModelsDir').addEventListener('click', openModelsFolder);
    byId('btnClearKey').addEventListener('click', clearKey);
    byId('btnClearLocalKey').addEventListener('click', clearLocalKey);
    byId('btnClearCustomKey').addEventListener('click', clearCustomKey);
    byId('btnClearSummaryDeepseekKey').addEventListener('click', clearSummaryDeepseekKey);
    byId('btnClearSummaryCustomKey').addEventListener('click', clearSummaryCustomKey);
    byId('btnClearSummaryLocalKey').addEventListener('click', clearSummaryLocalKey);
    byId('setTranslationProvider').addEventListener('change', syncProviderDetails);
    byId('setSummaryProvider').addEventListener('change', syncProviderDetails);
    byId('setAsrCount').addEventListener('change', function () {
      byId('setAsrCompare').disabled = byId('setAsrCount').value === '1';
      if (byId('setAsrCount').value === '1') byId('setAsrCompare').checked = false;
    });

    ['optAsrCount', 'optCompare', 'optTranslationProvider', 'optDoSummary', 'optSummaryProvider'].forEach(function (id) {
      byId(id).addEventListener('change', function () {
        state.optionsDirty = true;
        if (id === 'optAsrCount') {
          var one = byId('optAsrCount').value === '1';
          byId('optCompare').disabled = one;
          if (one) byId('optCompare').checked = false;
        }
        if (id === 'optDoSummary') byId('optSummaryProvider').disabled = !byId('optDoSummary').checked;
      });
    });
    byId('btnApplyOptions').addEventListener('click', applyBatchOptions);
    byId('batchApplyAsrButtons').addEventListener('click', function (e) {
      var bp = e.target.closest('[data-batch-proof-apply]');
      if (bp) { applyAllProofBatch(bp.dataset.batchProofApply); return; }
      var ab = e.target.closest('[data-batch-apply-engine]');
      if (ab) applyBatchAsr(ab.dataset.batchApplyEngine);
    });


    var dirInput = byId('dirInput');
    byId('btnChooseDir').addEventListener('click', function () { if (window.__DESKTOP__) chooseDesktopFolder(); else dirInput.click(); });
    dirInput.addEventListener('change', async function (e) {
      var files = Array.prototype.slice.call(e.target.files || []);
      var list = files.map(function (f) { return {file: f, path: f.webkitRelativePath || f.name}; }).filter(function (x) { return isAudioName(x.file.name); });
      await uploadFileList(list);
      e.target.value = '';
    });

    var fileInput = byId('fileInput');
    byId('btnChooseFile').addEventListener('click', async function () {
      if (window.__DESKTOP__) {
        try {
          var ps = await window.pywebview.api.pick_files();
          if (ps && ps.length) await window.__desktopDropPaths(ps);
        } catch (e) { toast('无法选择音频文件：' + e.message); }
        return;
      }
      fileInput.click();
    });
    fileInput.addEventListener('change', async function (e) {
      var files = Array.prototype.slice.call(e.target.files || []);
      var list = files.filter(function (f) { return isAudioName(f.name); }).map(function (f) { return {file: f, path: f.name}; });
      await uploadFileList(list);
      e.target.value = '';
    });

    var dz = byId('dropzone');
    dz.addEventListener('click', function (e) { if (e.target && e.target.tagName !== 'BUTTON') { if (window.__DESKTOP__) chooseDesktopFolder(); else dirInput.click(); } });
    dz.addEventListener('dragover', function (e) { e.preventDefault(); dz.classList.add('drag'); });
    dz.addEventListener('dragleave', function () { dz.classList.remove('drag'); });
    dz.addEventListener('drop', async function (e) {
      e.preventDefault(); dz.classList.remove('drag');
      if (window.__DESKTOP__) return;  // pywebview DOM drop listener provides real paths -> window.__desktopDropPaths
      try {
        var items = Array.prototype.slice.call(e.dataTransfer.items || []);
        var roots = [];
        for (var i = 0; i < items.length; i++) {
          if (items[i].webkitGetAsEntry) { var en = items[i].webkitGetAsEntry(); if (en) roots.push(en); }
        }
        var out = [];
        if (roots.length) {
          for (var j = 0; j < roots.length; j++) await collectEntry(roots[j], '', out);
        } else {
          var fs = Array.prototype.slice.call(e.dataTransfer.files || []);
          for (var k = 0; k < fs.length; k++) out.push({file: fs[k], path: fs[k].webkitRelativePath || fs[k].name});
        }
        var audios = out.filter(function (x) { return isAudioName(x.file.name); });
        await uploadFileList(audios);
      } catch (err) { toast('拖入处理失败：' + err.message); }
    });

    // Desktop: allow dropping audio anywhere in the window (WebView2 does not
    // expose a full path through HTML5 files; the Python DOM listener handles it).
    var docDragDepth = 0;
    function _isFileDrag(e) {
      try {
        var ty = e.dataTransfer && e.dataTransfer.types;
        return !!(ty && Array.prototype.indexOf.call(ty, 'Files') >= 0);
      } catch (_) { return false; }
    }
    document.addEventListener('dragenter', function (e) {
      if (!window.__DESKTOP__ || !_isFileDrag(e)) return;
      e.preventDefault(); docDragDepth++; dz.classList.add('drag');
    });
    document.addEventListener('dragover', function (e) {
      if (!window.__DESKTOP__ || !_isFileDrag(e)) return;
      e.preventDefault(); docDragDepth = Math.max(1, docDragDepth);
      try { e.dataTransfer.dropEffect = 'copy'; } catch (_) {}
      dz.classList.add('drag');
    });
    document.addEventListener('dragleave', function (e) {
      if (!window.__DESKTOP__ || !_isFileDrag(e)) return;
      docDragDepth = Math.max(0, docDragDepth - 1);
      if (!docDragDepth) dz.classList.remove('drag');
    });
    document.addEventListener('drop', function (e) {
      if (!window.__DESKTOP__ || !_isFileDrag(e)) return;
      e.preventDefault(); docDragDepth = 0; dz.classList.remove('drag');
    });

    byId('batchList').addEventListener('click', function (e) {
      var c = e.target.closest('.batch-card');
      if (c) selectBatch(c.dataset.batchId, true).catch(function (err) { toast('读取批次失败：' + err.message); });
    });
    byId('groupList').addEventListener('click', function (e) {
      if (e.target.closest('.gc-skip')) return;
      var c = e.target.closest('.group-card');
      if (c) selectGroup(c.dataset.gid);
    });
    byId('groupList').addEventListener('change', async function (e) {
      var cb = e.target.closest('input[data-skip-summary-gid]');
      if (!cb) return;
      try {
        await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/groups/' + encodeURIComponent(cb.dataset.skipSummaryGid) + '/skip-summary',
          {skip: !!cb.checked});
        var gg = groupById(cb.dataset.skipSummaryGid);
        if (gg) { if (cb.checked) gg.skip_summary = true; else delete gg.skip_summary; }
        await loadBatches(); await refreshCurrent();
        toast(cb.checked ? '已勾选：本次“继续处理”时跳过这一篇的故事总结。' : '已取消：继续处理时会重新生成这一篇的总结。');
      } catch (err) { toast('设置失败：' + err.message); cb.checked = !cb.checked; }
    });
    byId('groupDetail').addEventListener('click', function (e) {
      var outLink = e.target.closest('a.out-link[data-output]');
      if (outLink) { e.preventDefault(); openOutput(outLink.dataset.output); return; }
      var ab = e.target.closest('[data-apply-engine]');
      if (ab) { applyAllAsr(ab.dataset.applyEngine); return; }
      if (e.target.closest('#btnExportSubtitles')) { exportGroupSubtitles(); return; }
      var paa = e.target.closest('[data-proof-apply-all]');
      if (paa) { applyAllProof(paa.dataset.proofApplyAll); return; }
      var pch = e.target.closest('[data-proof-choice]');
      if (pch) { resolveProofChoice(pch.dataset.proofId, pch.dataset.proofChoice, pch); return; }
      var plb = e.target.closest('[data-proof-listen-id]');
      if (plb) { playProofRange(plb.dataset.proofListenId, plb.dataset.proofListenStart, plb.dataset.proofListenEnd); return; }
      var lb = e.target.closest('[data-listen-start]');
      if (lb) { var ci = lb.closest('.conflict-item'); playConflictRange(lb.dataset.listenStart, lb.dataset.listenEnd, ci ? ci.dataset.unit : ''); return; }
      var b = e.target.closest('[data-resolve-choice]');
      if (!b) return;
      var item = b.closest('.conflict-item');
      if (!item) return;
      resolveConflict(item.dataset.unit, b.dataset.resolveChoice, item);
    });
    byId('groupDetail').addEventListener('change', function (e) {
      if (!e.target || e.target.id !== 'chkCompareDiffOnly') return;
      state.compareDiffOnly = !!e.target.checked;
      var cards = byId('groupDetail').querySelectorAll('#translationCompare .proof-card');
      for (var i = 0; i < cards.length; i++) cards[i].style.display = (state.compareDiffOnly && cards[i].dataset.diff !== '1') ? 'none' : '';
    });
    byId('groupDetail').addEventListener('keydown', function (e) {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      var pe = (e.target && e.target.closest) ? e.target.closest('[data-proof-choice][role="button"]') : null;
      if (!pe) return;
      e.preventDefault();
      resolveProofChoice(pe.dataset.proofId, pe.dataset.proofChoice, pe);
    });
    byId('btnProcess').addEventListener('click', async function () {
      try {
        var repair = !!(state.current && state.current.mixed_compare_legacy);
        byId('btnProcess').disabled = true;
        await api('/api/batches/' + encodeURIComponent(state.currentId) + '/process', {method: 'POST'});
        await loadBatches(); await refreshCurrent();
        toast(repair ? '正在重新生成校对结果（不再误报冲突）…' : '继续处理已开始');
      } catch (e) { toast('无法继续处理：' + e.message); byId('btnProcess').disabled = false; }
    });
    byId('btnEnd').addEventListener('click', async function () {
      if (!state.currentId) return;
      if (!confirm('结束任务将保留已完成的结果；字幕校对中还没确认的条目，会自动沿用主 ASR 的译文（左侧）作为最终字幕。确定结束？')) return;
      try {
        var er = await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/end', {});
        toast(er.auto_accepted ? ('任务已结束：' + er.auto_accepted + ' 条未确认字幕已自动沿用主 ASR 译文（左侧）。') : '任务已结束');
        await loadBatches(); await refreshCurrent();
      } catch (e) { toast('结束失败：' + e.message); }
    });
    byId('btnRescan').addEventListener('click', async function () {
      if (!state.currentId) return;
      try {
        await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/rescan', {});
        toast('已重新扫描…');
        await loadBatches(); await refreshCurrent();
      } catch (e) { toast('重新扫描失败：' + e.message); }
    });
    byId('btnClearTransCache').addEventListener('click', async function () {
      if (!confirm('清除翻译缓存后，下次翻译将全部重新调用 API。确定？')) return;
      try {
        await jsonPost('/api/translation-cache/clear', {});
        var tch = byId('transCacheHint'); if (tch) tch.textContent = '翻译缓存：0 句（重跑/续翻时复用，不重复花钱）';
        toast('翻译缓存已清除');
      } catch (e) { toast('清除失败：' + e.message); }
    });
    byId('btnSweepStorage').addEventListener('click', async function () {
      var b = byId('btnSweepStorage');
      b.disabled = true;
      try {
        var rr = await jsonPost('/api/maintenance/sweep', {});
        var msg = '已清理 ' + (rr.files || 0) + ' 个临时文件，释放 ' + (rr.freed_mb || 0) + ' MB';
        var h = byId('sweepHint'); if (h) h.textContent = msg;
        toast(msg);
      } catch (e) { toast('清理失败：' + e.message); }
      b.disabled = false;
    });
    byId('btnStop').addEventListener('click', async function () {
      if (!state.currentId) return;
      try {
        await jsonPost('/api/batches/' + encodeURIComponent(state.currentId) + '/cancel', {});
        toast('已请求停止，正在终止当前识别…');
        await loadBatches(); await refreshCurrent();
      } catch (e) { toast('停止失败：' + e.message); }
    });
    byId('btnDeleteBatch').addEventListener('click', deleteBatch);
    var backTop = byId('btnBackTop');
    function toggleBackTop() {
      var y = window.scrollY || document.documentElement.scrollTop || 0;
      backTop.classList.toggle('show', y > 240);
    }
    window.addEventListener('scroll', toggleBackTop, { passive: true });
    toggleBackTop();
    backTop.addEventListener('click', function () { window.scrollTo({ top: 0, behavior: 'smooth' }); });
    var logBox = document.querySelector('.logbox');
    if (logBox) logBox.addEventListener('toggle', function () { if (logBox.open) loadLog(); });
  }

  async function init() {
    bindEvents();
    setupDesktopUi();
    try {
      var ss = await api('/api/settings');
      state.settings = ss;
      setEngineLabelMap(ss.asr_models || []);
    } catch (e) {}
    try {
      await loadBatches();
      if (state.batches.length) {
        var auto = state.batches.filter(function (b) { return b.running; })[0] || state.batches[0];
        await selectBatch(auto.id, false);
      }
    } catch (e) { toast('初始化失败：' + e.message); }
    setInterval(poll, 2500);
  }

  function begin() {
    if (window.__DESKTOP__ && !(window.pywebview && window.pywebview.api)) {
      window.addEventListener('pywebviewready', init, {once: true});
      return;
    }
    init();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', begin);
  else begin();
})();
