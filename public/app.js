'use strict';

const $ = (id) => document.getElementById(id);
const state = {
  game: null, meta: null, busy: false, view: 'play',
  dictionaryPage: 1, dictionaryTotal: 0, dictionaryPageSize: 30,
  dictionaryQuery: '', dictionaryRequest: 0,
};
const algorithmNames = {
  alphabeta: 'α-β 搜索',
  expectimax: '图核 Expectimax',
  gpn_mcts: '证明数 GPN-MCTS',
  gumbel: 'Gumbel 图策略网络',
};
const actorNames = { opening: '开局', player: '你', computer: '接龙搭子' };
const escapeHTML = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
let toastTimer;
let searchTimer;

function toast(message, error = false) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').classList.toggle('error', error);
  $('toast').hidden = false;
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, error ? 5500 : 3200);
}

async function api(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 35000);
  try {
    const response = await fetch(path, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal, cache: 'no-store',
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || `请求未完成（${response.status}）`);
    return result;
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('本地算法等待超时，请刷新局面后重试。');
    if (error instanceof TypeError) throw new Error('暂时连接不到本地应用，请重新打开应用后再试。');
    throw error;
  } finally { clearTimeout(timeout); }
}

function setBusy(value) {
  state.busy = value;
  document.querySelectorAll('[data-busy-disable]').forEach((el) => { el.disabled = value; });
  const playing = state.game?.status === 'playing';
  $('move-input').disabled = value || !playing;
  $('move-button').disabled = value || !playing;
  $('hint-button').disabled = value || !playing;
  $('resign-button').disabled = value || !playing;
  $('move-button').innerHTML = value ? '<span class="spinner" aria-hidden="true"></span><span>计算中</span>' : '出招';
  $('move-form').setAttribute('aria-busy', String(value));
}

async function perform(action, errorTarget) {
  if (state.busy) return;
  setBusy(true);
  if (errorTarget) { $(errorTarget).hidden = true; $(errorTarget).textContent = ''; }
  try { await action(); }
  catch (error) {
    if (errorTarget) { $(errorTarget).textContent = error.message; $(errorTarget).hidden = false; }
    else toast(error.message, true);
  } finally { setBusy(false); }
}

function algorithmName(id) {
  return state.meta?.algorithms?.find((item) => item.id === id)?.name || algorithmNames[id] || id || '未知算法';
}

function renderMeta() {
  const m = state.meta;
  if (!m) return;
  $('dictionary-count').textContent = Number(m.dictionarySize || 0).toLocaleString('zh-CN');
  $('version').textContent = m.version ? `本地应用 · v${m.version}` : '本地应用';
  $('mode-label').textContent = state.game ? `${algorithmName(state.game.algorithm)} · ${state.game.dictionaryId}` : '本地四算法模式';
  $('opponent-subtitle').textContent = state.game ? algorithmName(state.game.algorithm) : '本地算法';
  $('stat-games').textContent = m.stats?.games ?? 0;
  $('stat-average').textContent = Number(m.stats?.averageSteps ?? 0).toLocaleString('zh-CN', { maximumFractionDigits: 1 });
  $('stat-best').textContent = m.stats?.bestChain ?? 0;
  const source = m.source || {};
  const name = source.name || '本地成语词库';
  if (/^https:\/\//.test(source.url || '')) $('dictionary-source').innerHTML = `词库来源：<a href="${escapeHTML(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHTML(name)}</a> · 当前对局使用 ${escapeHTML(state.game?.dictionaryId || 'full')}。`;
  else $('dictionary-source').textContent = `词库来源：${name} · 当前对局使用 ${state.game?.dictionaryId || 'full'}。`;
}

async function refreshMeta() { state.meta = await api('/api/meta'); renderMeta(); }

function decisionFooter(decision) {
  if (!decision) return '等待本局第一次算法决策';
  const stats = decision.stats || {};
  const parts = [decision.executedAlgorithm || state.game?.algorithm];
  if (Number.isFinite(stats.additionalStepsEstimate)) parts.push(`估计可续 ${stats.additionalStepsEstimate.toLocaleString('zh-CN', { maximumFractionDigits: 1 })} 步`);
  if (Number.isFinite(stats.completedDepth)) parts.push(`深度 ${stats.completedDepth}`);
  if (Number.isFinite(stats.nodes)) parts.push(`节点 ${stats.nodes}`);
  if (Number.isFinite(stats.cutoffs)) parts.push(`剪枝 ${stats.cutoffs}`);
  if (Number.isFinite(stats.ttHits)) parts.push(`表命中 ${stats.ttHits}`);
  if (Number.isFinite(stats.simulations)) parts.push(`模拟 ${stats.simulations}`);
  if (Number.isFinite(stats.solvedNodes)) parts.push(`精确节点 ${stats.solvedNodes}`);
  if (Number.isFinite(stats.boundPrunings)) parts.push(`界剪枝 ${stats.boundPrunings}`);
  if (Number.isFinite(stats.halvingEvaluated)) parts.push(`前瞻 ${stats.halvingEvaluated}`);
  if (decision.modelId) parts.push(`模型 ${decision.modelId}`);
  if (Number.isFinite(decision.elapsedMs)) parts.push(`${decision.elapsedMs < 1000 ? `${Math.round(decision.elapsedMs)} 毫秒` : `${(decision.elapsedMs / 1000).toFixed(1)} 秒`}`);
  return parts.join(' · ');
}

function renderGame(game) {
  if (!game) return;
  const previousLength = state.game?.history?.length || 0;
  state.game = game;
  const history = game.history || [];
  const last = history.at(-1);
  const steps = Math.max(0, history.length - 1);
  const playing = game.status === 'playing';
  $('view-play').classList.toggle('game-ended', !playing);
  if (last) {
    const letters = [...last.word];
    $('current-word').innerHTML = letters.map((letter, i) => `<span${i === letters.length - 1 ? ' class="last-character"' : ''}>${escapeHTML(letter)}</span>`).join('');
    $('current-pinyin').textContent = last.pinyin || '';
    $('current-explanation').textContent = last.explanation || '词库暂无释义。';
    $('current-explanation').title = last.explanation || '';
    $('current-label').innerHTML = `<span class="tiny-square"></span>${last.actor === 'opening' ? '开局成语' : (last.actor === 'player' ? '你的出招' : '搭子的出招')}`;
  }
  $('round-label').textContent = `已接 ${steps} 步`;
  $('difficulty-tag').textContent = `${algorithmName(game.algorithm)} · ${game.dictionaryId}`;
  $('player-moves').textContent = game.playerMoves ?? history.filter((row) => row.actor === 'player').length;
  $('chain-length').textContent = steps;
  $('history-count').textContent = `${steps} 步`;
  $('game-status-label').textContent = playing ? '进行中' : (game.endReason === 'stopped' ? '已主动结束' : '已接完');
  if (playing) {
    $('turn-copy').innerHTML = `轮到你了，接一个以 <b>${escapeHTML(game.requiredChar || '')}</b> 开头的成语`;
    $('input-label').textContent = '接下来，轮到你了';
    $('move-input').placeholder = `以“${game.requiredChar || ''}”开头的四字成语`;
  } else {
    $('turn-copy').textContent = game.message || `本局已结束，共接 ${steps} 步。`;
    $('input-label').textContent = '本局已结束';
    $('move-input').placeholder = '点击“另开一局”，再续一场';
    $('hint-card').hidden = true;
  }
  $('decision-reason').textContent = game.lastDecision?.reason || '搭子会尝试让接龙多走几步。它出招后，这里会显示决策依据。';
  $('decision-footer').textContent = decisionFooter(game.lastDecision);
  $('history-list').innerHTML = history.length ? history.map((row, i) => `<div class="history-row"><div class="history-avatar ${escapeHTML(row.actor)}">${row.actor === 'computer' ? icon('spark') : (row.actor === 'player' ? '你' : '起')}</div><div class="history-detail"><div class="history-main"><span class="history-word">${escapeHTML(row.word)}</span><span class="history-meta">${escapeHTML(actorNames[row.actor] || '记录')} · ${i === 0 ? '开局' : `第 ${i} 步`}</span></div><div class="history-meaning" title="${escapeHTML(row.explanation)}">${escapeHTML(row.explanation || '词库暂无释义')}</div></div></div>`).join('') : '<div class="empty-state">让第一个成语，落在这里。</div>';
  if (history.length !== previousLength) $('history-list').scrollTop = $('history-list').scrollHeight;
  $('export-button').disabled = !history.length;
  renderMeta();
  setBusy(state.busy);
}

function showView(view) {
  state.view = view;
  document.querySelectorAll('.view-panel').forEach((el) => { el.hidden = el.id !== `view-${view}`; });
  document.querySelectorAll('[data-view]').forEach((el) => {
    const active = el.dataset.view === view;
    el.classList.toggle('active', active);
    if (active) el.setAttribute('aria-current', 'page'); else el.removeAttribute('aria-current');
  });
  $('page-title').textContent = { play: '这一局，能接多远？', dictionary: '字里行间，自有天地。', help: '接龙之前，先识规则。' }[view];
  if (view === 'dictionary') loadDictionary();
  window.scrollTo({ top: 0, behavior: 'instant' });
}

async function loadDictionary() {
  const requestId = ++state.dictionaryRequest;
  $('dictionary-result-count').textContent = '正在查询当前词库…';
  $('previous-page').disabled = true;
  $('next-page').disabled = true;
  try {
    const result = await api(`/api/dictionary?q=${encodeURIComponent(state.dictionaryQuery)}&page=${state.dictionaryPage}`);
    if (requestId !== state.dictionaryRequest) return;
    state.dictionaryTotal = result.total || 0;
    state.dictionaryPage = result.page || state.dictionaryPage;
    state.dictionaryPageSize = result.pageSize || 30;
    const pages = Math.max(1, Math.ceil(state.dictionaryTotal / state.dictionaryPageSize));
    $('dictionary-result-count').textContent = `${state.game?.dictionaryId || 'full'} · ${state.dictionaryQuery ? `“${state.dictionaryQuery}” · ` : ''}共 ${state.dictionaryTotal.toLocaleString('zh-CN')} 条`;
    $('dictionary-grid').innerHTML = (result.items || []).length ? result.items.map((entry) => `<article class="word-card"><h3>${escapeHTML(entry.word)}</h3><div class="word-pinyin">${escapeHTML(entry.pinyin || '')}</div><p>${escapeHTML(entry.explanation || '词库暂无释义。')}</p></article>`).join('') : '<div class="empty-state">当前词库没有找到，试试更短的关键词。</div>';
    $('page-number').textContent = `第 ${state.dictionaryPage} / ${pages} 页`;
    $('previous-page').disabled = state.dictionaryPage <= 1;
    $('next-page').disabled = state.dictionaryPage >= pages;
  } catch (error) {
    if (requestId !== state.dictionaryRequest) return;
    $('dictionary-result-count').textContent = '词典暂时未能打开';
    $('dictionary-grid').innerHTML = `<div class="empty-state">${escapeHTML(error.message)}</div>`;
  }
}

function openSettings() {
  const algorithms = state.meta?.algorithms || [];
  $('algorithm-status-list').innerHTML = algorithms.map((item) => `<section class="mode-option"><span><strong>${escapeHTML(item.name)}</strong><small>${escapeHTML(item.description || '')}</small></span><span class="option-tag">${item.available ? '可用' : '不可用'}</span><p class="field-note">${escapeHTML(item.available ? (item.status || 'ready') : (item.reason || item.status || 'unknown'))}</p></section>`).join('') || '<p class="muted">状态尚未载入。</p>';
  $('settings-dialog').showModal();
}

function updateAlgorithmAvailability() {
  const id = $('algorithm-select').value;
  const selectedDict = $('dictionary-select').value;
  const item = state.meta?.algorithms?.find((entry) => entry.id === id);
  if (!item) {
    $('algorithm-availability').textContent = '';
    return;
  }
  if (!item.available) {
    $('algorithm-availability').textContent = `${item.name} 暂不可用：${item.reason || item.status}`;
    return;
  }
  if (id === 'gumbel' && item.dictionaryId && item.dictionaryId !== selectedDict) {
    $('algorithm-availability').textContent = `${item.name} 当前绑定词库为 ${item.dictionaryId}，请将词库范围切换为 ${item.dictionaryId} 后开局。`;
    return;
  }
  $('algorithm-availability').textContent = `${item.name} 当前可用。`;
}

function openNewGame() {
  if (state.busy) return;
  const algorithms = state.meta?.algorithms || [];
  for (const option of $('algorithm-select').options) {
    const item = algorithms.find((entry) => entry.id === option.value);
    option.disabled = item ? !item.available : option.value === 'gumbel';
  }
  $('algorithm-select').value = algorithms.find((item) => item.id === state.game?.algorithm && item.available)?.id || 'alphabeta';
  const dictionaries = state.meta?.dictionaries || [];
  for (const option of $('dictionary-select').options) {
    const item = dictionaries.find((entry) => entry.id === option.value);
    if (item) option.textContent = `${item.id} · ${Number(item.count).toLocaleString('zh-CN')} 条`;
  }
  $('dictionary-select').value = state.game?.dictionaryId || 'full';
  $('opening-input').value = '';
  $('new-game-error').hidden = true;
  $('new-game-note').textContent = state.game?.status === 'playing' ? '新对局会替换当前对局；算法和词库只在新局切换。' : '选择算法与词库，搭子将为你准备开局成语。';
  updateAlgorithmAvailability();
  $('new-game-dialog').showModal();
}

function confirmAction(title, description) {
  $('confirm-title').textContent = title;
  $('confirm-description').textContent = description;
  $('confirm-dialog').returnValue = '';
  $('confirm-dialog').showModal();
  return new Promise((resolve) => {
    $('confirm-dialog').addEventListener('close', () => resolve($('confirm-dialog').returnValue === 'yes'), { once: true });
  });
}

document.querySelectorAll('[data-view]').forEach((button) => button.addEventListener('click', () => showView(button.dataset.view)));
document.querySelector('.brand').addEventListener('click', (event) => { event.preventDefault(); showView('play'); });
$('settings-button').addEventListener('click', openSettings);
$('mode-badge').addEventListener('click', openSettings);
$('new-game-button').addEventListener('click', openNewGame);
$('algorithm-select').addEventListener('change', updateAlgorithmAvailability);
$('dictionary-select').addEventListener('change', updateAlgorithmAvailability);
document.querySelectorAll('[data-close-dialog]').forEach((button) => button.addEventListener('click', () => $(button.dataset.closeDialog).close()));
$('confirm-cancel').addEventListener('click', () => $('confirm-dialog').close('no'));
$('confirm-accept').addEventListener('click', () => $('confirm-dialog').close('yes'));

let composing = false;
$('move-input').addEventListener('compositionstart', () => { composing = true; });
$('move-input').addEventListener('compositionend', () => { composing = false; });
$('move-input').addEventListener('keydown', (event) => { if (event.key === 'Enter' && (event.isComposing || composing || event.keyCode === 229)) event.preventDefault(); });
$('move-input').addEventListener('input', () => { $('move-error').hidden = true; });
$('move-form').addEventListener('submit', (event) => {
  event.preventDefault();
  if (composing || state.busy || state.game?.status !== 'playing') return;
  const word = $('move-input').value.trim();
  if (!word) { $('move-input').focus(); return; }
  perform(async () => {
    const game = await api('/api/game/move', { word, gameId: state.game.id, revision: state.game.revision });
    renderGame(game);
    $('move-input').value = '';
    $('hint-card').hidden = true;
    if (game.status !== 'playing') toast(game.message || '本局已结束，可以另开一局。');
    await refreshMeta();
  }, 'move-error').then(() => { if (state.game?.status === 'playing') $('move-input').focus(); });
});

$('hint-button').addEventListener('click', () => perform(async () => {
  const result = await api('/api/game/hint', { gameId: state.game.id, revision: state.game.revision });
  state.game.revision = result.revision;
  const hints = result.hints || [];
  $('hint-list').innerHTML = hints.length ? hints.map((entry) => `<button class="hint-item" type="button" data-hint-word="${escapeHTML(entry.word)}">${escapeHTML(entry.word)}<small>${escapeHTML(entry.explanation || '')}</small></button>`).join('') : '<p class="muted">当前没有可用的提示。</p>';
  $('hint-card').hidden = false;
  if (window.innerWidth <= 760) $('hint-card').scrollIntoView({ behavior: 'smooth', block: 'center' });
}));
$('hint-list').addEventListener('click', (event) => {
  const button = event.target.closest('[data-hint-word]');
  if (!button || state.busy || state.game?.status !== 'playing') return;
  $('move-input').value = button.dataset.hintWord;
  $('move-error').hidden = true;
  $('move-input').focus();
});
$('close-hints').addEventListener('click', () => { $('hint-card').hidden = true; });

$('new-game-form').addEventListener('submit', (event) => {
  event.preventDefault();
  perform(async () => {
    const opening = $('opening-input').value.trim();
    const game = await api('/api/game/new', {
      algorithm: $('algorithm-select').value, dictionaryId: $('dictionary-select').value,
      ...(opening ? { opening } : {}),
    });
    renderGame(game);
    $('move-input').value = '';
    $('move-error').hidden = true;
    $('hint-card').hidden = true;
    $('new-game-dialog').close();
    showView('play');
    await refreshMeta();
  }, 'new-game-error').then(() => { if (!$('new-game-dialog').open) $('move-input').focus(); });
});

$('resign-button').addEventListener('click', async () => {
  if (state.busy || state.game?.status !== 'playing') return;
  if (!await confirmAction('这局先到这里？', '主动结束后，本局步数不计入平均和最长纪录。')) return;
  perform(async () => {
    renderGame(await api('/api/game/resign', { gameId: state.game.id, revision: state.game.revision }));
    $('hint-card').hidden = true;
    $('move-input').value = '';
    await refreshMeta();
    toast(state.game.message || '本局已结束。');
  });
});

$('export-button').addEventListener('click', () => {
  const game = state.game;
  if (!game?.history?.length) return;
  const lines = [
    '字有回响 · 成语接龙对局记录', `导出时间：${new Date().toLocaleString('zh-CN')}`,
    `算法：${algorithmName(game.algorithm)} (${game.algorithm})`, `词库：${game.dictionaryId}`,
    `vocabHash：${game.vocabHash}`, `rulesVersion：${game.rulesVersion}`, `revision：${game.revision}`,
    `已接步数：${Math.max(0, game.history.length - 1)}`,
    `状态：${game.message || game.status}`, `实际决策：${JSON.stringify(game.lastDecision || null, null, 2)}`, '',
    ...game.history.flatMap((row, index) => [`${index === 0 ? '开局' : `第 ${index} 步`} · ${actorNames[row.actor] || row.actor}：${row.word}`, row.pinyin || '', row.explanation || '', '']),
    '规则：四字成语、首尾同字、本局不可重复；以当前词库为准。',
  ];
  const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `成语接龙-${new Date().toISOString().slice(0, 10)}-${String(game.id || '对局').slice(0, 8)}.txt`;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
  toast('本局记录已导出。');
});

$('dictionary-search').addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { state.dictionaryQuery = $('dictionary-search').value.trim(); state.dictionaryPage = 1; loadDictionary(); }, 250);
});
$('previous-page').addEventListener('click', () => { if (state.dictionaryPage > 1) { state.dictionaryPage--; loadDictionary(); } });
$('next-page').addEventListener('click', () => { if (state.dictionaryPage * state.dictionaryPageSize < state.dictionaryTotal) { state.dictionaryPage++; loadDictionary(); } });

async function keepAlive() { try { await fetch('/api/health', { cache: 'no-store' }); } catch {} }
async function syncGame() {
  if (state.busy || document.hidden) return;
  try {
    const [game, meta] = await Promise.all([api('/api/game'), api('/api/meta')]);
    state.meta = meta;
    if (game?.id && (game.revision !== state.game?.revision || game.id !== state.game?.id)) renderGame(game);
    else renderMeta();
  } catch {}
}
keepAlive();
setInterval(keepAlive, 60000);
setInterval(syncGame, 5000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) syncGame(); });

async function init() {
  setBusy(true);
  try {
    const [meta, game] = await Promise.all([api('/api/meta'), api('/api/game')]);
    state.meta = meta;
    renderGame(game);
    renderMeta();
  } catch (error) {
    $('current-explanation').textContent = '暂时未能载入对局。请检查应用是否已经启动。';
    $('move-error').textContent = error.message;
    $('move-error').hidden = false;
    toast(error.message, true);
  } finally { setBusy(false); }
}

init();
