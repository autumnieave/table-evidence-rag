import { useState, useRef, useEffect } from 'react';
import './App.css';
import ChartView from './ChartView';
import { referenceAnchor, remarkEvidenceCitations, revealReference, splitReferenceEntries } from './referenceGroups';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import rehypeHighlight from 'rehype-highlight';
import 'highlight.js/styles/github.css'; // 代码高亮样式

// VITE_API_URL 为空串时走同源相对路径（docker 版经 Nginx 反代到后端）；本地 dev 由 qa-frontend/.env 提供 http://localhost:8000
const API_URL = import.meta.env.VITE_API_URL ?? '';
const STORAGE_KEY = 'chatHistory';
const SESSIONS_KEY = 'chatSessionsV2';
const MAX_SESSIONS = 5;
const EMPTY_MESSAGES = [];

// 演示模式：答案正文与引用原文按数据版权脱敏，仅保留界面结构（VITE_DEMO_MASK=1 或 URL 带 ?demo=1）
const DEMO_MASK = import.meta.env.VITE_DEMO_MASK === '1'
  || new URLSearchParams(window.location.search).has('demo');
const MASK_REF_TEXT = '引用内容';
const MASK_REF_NAME = '引用来源';
const MASK_REF_IMAGE = '引用配图';
const mask = (value, placeholder) => (DEMO_MASK ? placeholder : value);

// 研报原文为 LaTeX 转换产物，含 $1 8 . 9 0 \%$ 这类排版残留；
// 展示前轻量清洗，避免用户读到乱码级上下文。只作用于「数字命中位置」的上下文展示，
// 不改动后端核验口径，也不动「原文片段」正文。
const deLatex = (value) => (value || '')
  .replace(/\$([^$]{1,120})\$/g, (_m, body) => body.replace(/\s+/g, ''))
  .replace(/\$([^$]*)$/, (_m, body) => body.replace(/\s+/g, ''))
  .replace(/\\([%$&#_{}])/g, '$1')
  .replace(/\\[a-zA-Z]+/g, ' ')
  .replace(/[{}]/g, '')
  .replace(/\\/g, '')
  .replace(/\s+/g, ' ')
  .trim();

// 演示模式下的正文呈现：固定五行高，把「演示内容」放在中间那行的正中间（水平+垂直居中）。
// 目的只是把版式撑起来；配合右上角「演示模式」角标即可读懂。
const DemoAnswer = () => (
  <div
    className="grid h-[120px] rounded-xl border border-amber-200 bg-amber-50/40"
    style={{ gridTemplateRows: 'repeat(5, minmax(0, 1fr))' }}
  >
    <div className="row-start-3 flex items-center justify-center text-sm text-amber-700 select-none">
      演示内容
    </div>
  </div>
);

// 会话工具：每个会话独立 id / user_id（隔离后端记忆），最多 MAX_SESSIONS 个
const genId = () => 's-' + Date.now() + '-' + Math.random().toString(36).slice(2, 8);
const makeSession = (messages = []) => {
  const id = genId();
  const firstUser = (messages || []).find(m => m.role === 'user');
  return {
    id,
    title: (firstUser?.content || '新对话').slice(0, 18),
    userId: 'session-' + id,
    messages: messages || [],
  };
};

// 图片路径归一化：后端返回 /result/xxx（相对）或 http(s) 直链
const resolveImageUrl = (url) => {
  if (!url) return '';
  return url.startsWith('http') ? url : `${API_URL}${url}`;
};

// 从 Windows/Linux 路径中取文件名
const basename = (p) => {
  if (!p) return '';
  const parts = String(p).split(/[\\/]+/).filter(Boolean);
  return parts[parts.length - 1] || p;
};

const formatTime = (ts) => {
  if (!ts) return '';
  try {
    return new Date(ts).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
};

// 模式定义
const MODES = [
  { key: 'agent', label: 'Agent 分析', desc: '查数字和对比 · 查财务数据库并生成图表，也支持研报', placeholder: '查财务数字、做对比分析，如「对比东阿阿胶与云南白药的盈利能力」', active: 'bg-green-500', badge: 'bg-green-100 text-green-600' },
];

// 后端 Agent 阶段事件 → 前端提示文案
const STAGE_COPY = {
  parse: '正在分析问题…',
  thinking: '正在思考下一步…',
  search_reports: '正在检索研报内容…',
  query_financial: '正在查询财务数据并生成图表（约 1-2 分钟）…',
  generate: '正在生成答案…',
};

// 各模式推荐问题（点击即发送）
const SUGGESTIONS = {
  agent: [
    { icon: '📊', q: '分析万邦德2023年营收结构并生成图表' },
    { icon: '⚖️', q: '对比东阿阿胶与云南白药的盈利能力' },
    { icon: '📄', q: '药明康德2024年研报主要观点是什么？' },
    { icon: '📈', q: '云南白药近三年净利润趋势如何？' },
  ],
};

// 引用来源核验标记：三态——来源缺失（红）/ 有数字或断言未命中（黄，需人工复核）/
// 全部命中且文件可溯源（绿）。不暴露 exact/fuzzy 这类实现术语。
const CitationBadge = ({ citation, claims }) => {
  if (!citation) return null;
  // 只要有数字或 Claim 未在引用原文命中，就不能再亮绿灯（原实现只看 status）。
  const claimMissing = Array.isArray(claims)
    && claims.some(c => Array.isArray(c.missing_numbers) && c.missing_numbers.length > 0);
  const partial = (citation.nums > 0 && citation.num_hit < citation.nums) || claimMissing;
  let entry = null;
  if (citation.status === 'missing') {
    entry = ['bg-red-100 text-red-700', '来源未核验', '引用文件在语料库中不存在'];
  } else if (partial) {
    entry = ['bg-amber-100 text-amber-700', '部分核对/需人工复核', '部分数字或断言未在引用原文中命中'];
  } else if (citation.status === 'exact' || citation.status === 'fuzzy') {
    entry = ['bg-green-100 text-green-700', '来源已核对', '文件名与语料库中的研报一致'];
  }
  if (!entry) return null;
  const [cls, label, tip] = entry;
  return (
    <span className={`inline-block px-1.5 py-0.5 rounded text-[11px] font-medium whitespace-nowrap ${cls}`} title={tip}>
      {label}
    </span>
  );
};

// 从 localStorage 读取会话列表（优先新格式，兼容旧版单会话历史）
const loadSessions = () => {
  try {
    const stored = localStorage.getItem(SESSIONS_KEY);
    if (stored) {
      const parsed = JSON.parse(stored);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed
          .filter(s => s && Array.isArray(s.messages))
          .map(s => ({
            ...s,
            userId: s.userId || ('session-' + s.id),
            messages: (s.messages || []).filter(m => !m.isStreaming),
          }))
          .slice(-MAX_SESSIONS);
      }
    }
    const legacy = localStorage.getItem(STORAGE_KEY);
    if (legacy) {
      const parsed = JSON.parse(legacy);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return [makeSession(parsed.filter(m => !m.isStreaming))];
      }
    }
  } catch (e) {
    console.warn('读取会话失败:', e);
  }
  return [makeSession()];
};

// 保存会话列表到 localStorage（每会话最多 50 条）
const saveSessions = (sessions) => {
  try {
    const toStore = sessions.map(s => ({
      ...s,
      messages: (s.messages || []).filter(m => !m.isStreaming).slice(-50),
    }));
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(toStore));
  } catch (e) {
    console.warn('保存会话失败:', e);
  }
};


const makeMessagePair = (question) => {
  const ts = Date.now();
  const userMsg = { id: `u-${ts}`, role: 'user', content: question, ts };
  const aiMsg = {
    role: 'assistant',
    content: '',
    image: [],
    references: [],
    chart_json: null,
    cache_hit: false,
    cache_layer: null,
    route: null,
    id: `a-${ts}`,
    ts,
    isStreaming: true,
  };
  return [userMsg, aiMsg];
};

function App() {
  const [sessions, setSessions] = useState(loadSessions);
  const [activeId, setActiveId] = useState(null);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [mode] = useState('agent'); // 前端固定 Agent 模式；自研 RAG / 多轮澄清仅供 CLI 本地测试
  const [stage, setStage] = useState(null); // 后端阶段事件（agent 等待期反馈）
  const [health, setHealth] = useState({ status: 'checking', collection: '' });
  const [copiedId, setCopiedId] = useState(null);
  const [previewImage, setPreviewImage] = useState(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [sessionHint, setSessionHint] = useState(false);
  const [mobileSessionsOpen, setMobileSessionsOpen] = useState(false);
  const messagesEndRef = useRef(null);
  const taRef = useRef(null);
  const abortRef = useRef(null);

  const activeSession = sessions.find(s => s.id === activeId) || sessions[0] || null;
  const messages = activeSession?.messages || EMPTY_MESSAGES;

  // 会话级更新工具：消息只存在于当前会话（列表为唯一数据源）
  const patchActiveMessages = (fn) => {
    setSessions(prev => {
      const target = prev.find(s => s.id === activeId) || prev[0];
      if (!target) return prev;
      return prev.map(s => (s.id === target.id ? { ...s, messages: fn(s.messages || []) } : s));
    });
  };
  const appendMessages = (...newMsgs) => patchActiveMessages(msgs => [...msgs, ...newMsgs]);
  const updateMessage = (id, patch) => patchActiveMessages(msgs => msgs.map(m => (m.id === id ? { ...m, ...patch } : m)));

  // 后端健康检查（每 15 秒轮询）
  useEffect(() => {
    let cancelled = false;
    const check = async () => {
      try {
        const res = await fetch(`${API_URL}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (!cancelled) setHealth({ status: 'ok', collection: data.collection || '' });
      } catch {
        if (!cancelled) setHealth({ status: 'down', collection: '' });
      }
    };
    check();
    const timer = setInterval(check, 15000);
    return () => { cancelled = true; clearInterval(timer); };
  }, []);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // 自动持久化会话列表到 localStorage
  useEffect(() => {
    saveSessions(sessions);
  }, [sessions]);

  // 输入框自动增高（最高 160px）
  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = Math.min(ta.scrollHeight, 160) + 'px';
  }, [input]);

  const copyText = async (id, text) => {
    try {
      let ok = false;
      if (navigator.clipboard && window.isSecureContext) {
        try {
          await navigator.clipboard.writeText(text);
          ok = true;
        } catch {
          ok = false;
        }
      }
      if (!ok) {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        ta.style.top = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        ok = document.execCommand('copy');
        document.body.removeChild(ta);
      }
      if (ok) {
        setCopiedId(id);
        setTimeout(() => setCopiedId(null), 1500);
      } else {
        console.warn('复制失败: 浏览器未授权剪贴板');
      }
    } catch (e) {
      console.warn('复制失败:', e);
    }
  };

  const newSession = () => {
    if (isLoading) return;
    if (sessions.length >= MAX_SESSIONS) {
      setSessionHint(true);
      setTimeout(() => setSessionHint(false), 2000);
      return;
    }
    const s = makeSession();
    setSessions(prev => [...prev, s]);
    setActiveId(s.id);
    setMobileSessionsOpen(false);
    setInput('');
    setStage(null);
  };

  const deleteSession = (id) => {
    if (isLoading) return;
    setSessions(prev => {
      const next = prev.filter(s => s.id !== id);
      return next.length ? next : [makeSession()];
    });
    if (id === activeId) setActiveId(null);
    setStage(null);
  };

  const stopGeneration = () => {
    abortRef.current?.abort();
  };

  const sendMessage = async (textOverride) => {
    const question = (textOverride ?? input).trim();
    if (!question || isLoading) return;

    const [userMsg, aiMsg] = makeMessagePair(question);
    const aiMsgId = aiMsg.id;
    appendMessages(userMsg, aiMsg);
    // 会话标题取首问
    if (activeSession && activeSession.title === '新对话') {
      setSessions(prev => prev.map(s => (s.id === activeSession.id ? { ...s, title: question.slice(0, 18) } : s)));
    }
    setInput('');
    setIsLoading(true);
    setStage(null);

    // Agent 模式：SSE 流式（支持中途停止）（支持中途停止）
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, mode, user_id: activeSession?.userId || ('session-' + (activeSession?.id || 'anon')) }),
        signal: controller.signal,
      });
      if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
          const d = await response.json();
          detail = typeof d?.detail === 'string' ? d.detail : (d?.detail ? JSON.stringify(d.detail) : detail);
        } catch { /* 忽略 */ }
        const err = new Error(detail);
        err.status = response.status;
        err.retryAfter = response.headers.get('Retry-After');
        throw err;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let fullContent = '';
      let image = [];
      let references = [];
      let chartJson = null;
      let lineBuffer = ''; // SSE 事件可能跨 TCP 分片，必须缓存残行
      let sawReports = false; // 本次是否走过研报检索（用于引用缺失自诊断）
      let finalPhase = false; // final 之后的终稿阶段：静默累积，等 done 一次性落地
      let cacheHit = false; // 来自 meta.cache_hit（精确/语义缓存）
      let cacheLayer = null; // exact / semantic
      let route = null; // sql / rag：由 stage 事件推断意图路由

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        lineBuffer += decoder.decode(value, { stream: true });
        const lines = lineBuffer.split('\n');
        lineBuffer = lines.pop() || ''; // 最后一段可能不完整，留到下个分片再拼

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const data = line.slice(6);
          if (data === '[DONE]') continue;

          try {
            const parsed = JSON.parse(data);
            if (parsed.type === 'meta') {
              image = parsed.image || [];
              references = parsed.references || [];
              if (parsed.chart_json) chartJson = parsed.chart_json;
              if (parsed.cache_hit) {
                cacheHit = true;
                cacheLayer = parsed.cache_layer || 'exact';
                updateMessage(aiMsgId, { cache_hit: true, cache_layer: cacheLayer });
              }
            } else if (parsed.type === 'stage') {
              setStage(parsed.stage);
              if (parsed.stage === 'search_reports') { sawReports = true; route = 'rag'; }
              if (parsed.stage === 'query_financial') route = 'sql';
            } else if (parsed.type === 'final') {
              // 混合题：草稿与终稿高度重复，逐字重放会像"打印两遍"——改为静默累积，等 done 一次性落地
              finalPhase = true;
              fullContent = '';
            } else if (parsed.type === 'content') {
              fullContent += parsed.text;
              if (!finalPhase) { // 终稿阶段不逐字重放
                updateMessage(aiMsgId, { content: fullContent, image, references, chart_json: chartJson });
              }
            } else if (parsed.type === 'done') {
              setStage(null);
              updateMessage(aiMsgId, { content: fullContent, image, references, chart_json: chartJson, isStreaming: false, refsMissing: sawReports && references.length === 0, cache_hit: cacheHit, cache_layer: cacheLayer, route });
            } else if (parsed.type === 'error') {
              setStage(null);
              updateMessage(aiMsgId, { content: `❌ ${parsed.message || '生成出错'}`, isStreaming: false, error: true });
            }
          } catch {
            // 忽略解析错误
          }
        }
      }
    } catch (error) {
      if (error.name === 'AbortError') {
        // 用户点击「停止」中断
        updateMessage(aiMsgId, { content: '⏹ 已停止生成', isStreaming: false, stopped: true });
      } else if (error.status === 429) {
        const retry = parseInt(error.retryAfter || '0', 10);
        const wait = retry > 0 ? `，请 ${retry} 秒后重试` : '，请稍后重试';
        updateMessage(aiMsgId, {
          content: `⏳ 请求过于频繁${wait}`,
          isStreaming: false,
          rateLimited: true,
          retryAfter: retry || null,
          question,
        });
      } else if (error.status === 401 || error.status === 403) {
        updateMessage(aiMsgId, { content: `🔒 鉴权失败（HTTP ${error.status}）：请检查前端配置的 API Key`, isStreaming: false, error: true, question });
      } else {
        console.error('请求失败:', error);
        updateMessage(aiMsgId, { content: `❌ 请求失败（${error.message || '未知错误'}），请检查后端服务是否启动`, isStreaming: false, error: true, question });
      }
    } finally {
      abortRef.current = null;
      setIsLoading(false);
      setStage(null);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const clearHistory = () => {
    if (isLoading) return;
    if (!confirmClear) {
      setConfirmClear(true);
      setTimeout(() => setConfirmClear(false), 2500);
      return;
    }
    setSessions(prev => prev.map(session => session.id === activeSession?.id
      ? { ...session, title: '新对话', userId: makeSession().userId, messages: [] }
      : session));
    setInput('');
    setStage(null);
    setConfirmClear(false);
  };

  // 渲染图片（点击放大）
  const renderImages = (msg) => {
    if (!msg.image || msg.image.length === 0) return null;
    return (
      <div className="mt-3 grid gap-2">
        {msg.image.map((img, idx) => (
          <img
            key={idx}
            src={resolveImageUrl(img)}
            alt="图表"
            className="max-w-full rounded-lg border border-gray-200 cursor-zoom-in hover:opacity-90 transition-opacity"
            onClick={() => setPreviewImage(resolveImageUrl(img))}
          />
        ))}
      </div>
    );
  };

  // 渲染引用（可展开原文）
  const renderReferences = (msg) => {
    if (!msg.references || msg.references.length === 0) return null;
    // 演示模式只展示第一条引用的完整格式框架，其余折成省略号（保留真实条数）
    const refs = DEMO_MASK ? msg.references.slice(0, 1) : msg.references;
    const hiddenRefs = msg.references.length - refs.length;
    const { used, other } = splitReferenceEntries(msg.content, refs);
    const groups = [
      { label: '答案明确引用', entries: used, expanded: false },
      { label: '其他检索材料', entries: other, expanded: false },
    ].filter(group => group.entries.length > 0);

    // 高亮命中数字在原文上下文中的位置（展示前清洗 LaTeX 排版残留）
    const renderHitContext = (h) => {
      const context = deLatex(h.context);
      const idx = context.indexOf(h.num);
      if (idx < 0) return context;
      return (
        <>
          {context.slice(0, idx)}
          <mark className="bg-yellow-100 text-green-700 font-semibold px-0.5 rounded">{h.num}</mark>
          {context.slice(idx + h.num.length)}
        </>
      );
    };
    return (
      <div className="mt-3 space-y-1.5">
        <div className="font-medium text-gray-600 text-sm">📚 证据与检索材料（{msg.references.length}）</div>
        {groups.map(group => (
          <details key={group.label} open={group.expanded} className="space-y-1.5">
            <summary className="text-xs text-gray-600 cursor-pointer select-none">
              {group.label}（{group.entries.length}）
            </summary>
            {group.entries.map(({ reference: ref, index: idx }) => {
          const citation = ref.citation;
          const unhit = citation?.unhit || [];
          return (
            <div key={idx} id={referenceAnchor(msg.id, idx)} tabIndex={-1} className="border border-gray-200 rounded-lg p-2 bg-gray-50/60 focus:ring-2 focus:ring-blue-300">
              <div className="flex items-center justify-between gap-2">
                <span className="text-gray-700 text-xs font-medium truncate" title={DEMO_MASK ? '' : (citation?.located || ref.paper_path || '')}>
                  {idx + 1}. {mask(basename(ref.paper_path) || '未知来源', MASK_REF_NAME)}
                </span>
                <CitationBadge citation={citation} claims={ref.claims} />
              </div>
              {ref.evidence_id && !DEMO_MASK && (
                <details className="text-[10px] text-gray-400 mt-1 break-all">
                  <summary className="cursor-pointer">内部溯源编号</summary>
                  {ref.evidence_id}
                </details>
              )}
              {ref.paper_image && ref.chunk_type !== 'table' && (
                <div className="text-[11px] text-gray-400 truncate mt-1">📊 {mask(basename(ref.paper_image), MASK_REF_IMAGE)}</div>
              )}
              {ref.chunk_type === 'table' && ref.markdown && (
                <details className="mt-1.5 rounded border border-gray-200 bg-white/80 overflow-auto max-h-64 p-1.5">
                  <summary className="text-[10px] text-gray-400 mb-1 cursor-pointer">
                    表格结构化内容{ref.markdown_truncated ? '（已截断）' : ''}
                  </summary>
                  <div className="prose prose-xs max-w-none text-[11px] [&_table]:text-[11px] [&_th]:px-1.5 [&_td]:px-1.5 [&_th]:py-0.5 [&_td]:py-0.5">
                    <Markdown remarkPlugins={[remarkGfm]}>{mask(ref.markdown, MASK_REF_TEXT)}</Markdown>
                  </div>
                </details>
              )}
              {ref.parent_markdown && (
                <details className="mt-1">
                  <summary className="text-[11px] text-gray-500 cursor-pointer select-none">
                    展开原表（扩展核查材料）
                  </summary>
                  <div className="prose prose-xs max-w-none text-[11px] overflow-auto max-h-64">
                    <Markdown remarkPlugins={[remarkGfm]}>{mask(ref.parent_markdown, MASK_REF_TEXT)}</Markdown>
                  </div>
                </details>
              )}
              {citation && citation.nums > 0 && (
                citation.num_hit === citation.nums ? (
                  <div className="text-[11px] text-gray-400 mt-1">✓ {citation.nums} 个数字已与研报原文核对</div>
                ) : (
                  <details className="mt-1">
                    <summary className="text-[11px] text-orange-600 cursor-pointer select-none">
                      数字核验明细（{unhit.length} 个未命中）
                    </summary>
                    <div className="text-[11px] text-gray-500 mt-1 space-y-0.5 bg-white/70 rounded p-1.5">
                      <div>
                        数字命中：
                        <span className="text-orange-600 font-medium">{citation.num_hit}/{citation.nums}</span>
                      </div>
                      <div>未命中数字：<span className="text-red-600">{unhit.join('、')}</span></div>
                    </div>
                  </details>
                )
              )}
              {ref.claims && ref.claims.length > 0 && (
                <details className="mt-1">
                  <summary className="text-[11px] text-gray-400 cursor-pointer hover:text-gray-600 select-none">
                    数字断言定位（{ref.claims.length}）
                  </summary>
                  <div className="text-[11px] text-gray-500 mt-1 space-y-1.5 bg-white/70 rounded p-1.5 max-h-40 overflow-y-auto">
                    {ref.claims.slice(0, 5).map((c, i) => (
                      <div key={i} className="leading-relaxed">
                        <div className="text-gray-600">· {mask(c.claim, MASK_REF_TEXT)}</div>
                        <div className="text-gray-400 pl-3">
                          ↳ 命中：
                          <span className="text-green-700 font-medium">
                            {(c.matched_numbers || []).join('、') || '—'}
                          </span>
                          {c.missing_numbers && c.missing_numbers.length > 0 && (
                            <span className="text-orange-600">
                              {' '}· 未在本文命中：{c.missing_numbers.join('、')}
                            </span>
                          )}
                        </div>
                        {c.evidence && c.evidence[0] && (
                          <div className="text-gray-400 pl-3">
                            「…{mask(c.evidence[0].text, MASK_REF_TEXT)}…」
                          </div>
                        )}
                      </div>
                    ))}
                    {ref.claims.length > 5 && (
                      <div className="text-[10px] text-gray-400">
                        （另有 {ref.claims.length - 5} 条断言未展开）
                      </div>
                    )}
                  </div>
                </details>
              )}
              {ref.chunk_type !== 'table' && ref.text && (
                <details className="mt-1">
                  <summary className="text-[11px] text-gray-400 cursor-pointer hover:text-gray-600 select-none">
                    {`原文片段（${ref.chunk_total ? `第 ${ref.chunk_index + 1}/${ref.chunk_total} 块 · ` : ''}${ref.text_truncated ? `前 ${ref.text.length} 字 / 共 ${ref.text_total} 字` : `共 ${ref.text_total || ref.text.length} 字`}）`}
                  </summary>
                  <div className="text-[11px] text-gray-500 mt-1 whitespace-pre-wrap max-h-28 overflow-y-auto">{mask(ref.text, MASK_REF_TEXT)}</div>
                </details>
              )}

              {ref.chunk_type !== 'table' && ref.full_text && (
                <details className="mt-1">
                  <summary className="text-[11px] text-gray-400 cursor-pointer hover:text-gray-600 select-none">
                    {`引用原文全文（共 ${ref.full_text.length} 字）`}
                  </summary>
                  <div className="text-[11px] text-gray-500 mt-1 whitespace-pre-wrap max-h-40 overflow-y-auto">{mask(ref.full_text, MASK_REF_TEXT)}</div>
                </details>
              )}
              {citation && citation.hits_context && citation.hits_context.length > 0 && (
                <details className="mt-1">
                  <summary className="text-[11px] text-gray-400 cursor-pointer hover:text-gray-600 select-none">
                    数字命中位置（{citation.hits_context.length} 处 · 研报全文上下文）
                  </summary>
                  <div className="text-[11px] text-gray-500 mt-1 space-y-1 bg-white/70 rounded p-1.5 max-h-40 overflow-y-auto">
                    {citation.hits_context.map((h, i) => (
                      <div key={i} className="leading-relaxed">
                        <span className="text-green-700 font-medium mr-1">#{h.num}</span>
                        <span>…{DEMO_MASK ? MASK_REF_TEXT : renderHitContext(h)}…</span>
                      </div>
                    ))}
                  </div>
                  {!DEMO_MASK && (
                    <div className="text-[10px] text-gray-400 mt-1 pt-1 border-t border-gray-200/70">
                      原文含 LaTeX 排版残留，展示前已清洗
                    </div>
                  )}
                </details>
              )}
            </div>
          );
            })}
          </details>
        ))}
        {hiddenRefs > 0 && (
          <div className="text-center text-xs text-gray-400 py-1 select-none">
            ⋯ 其余 {hiddenRefs} 条已省略 ⋯
          </div>
        )}
      </div>
    );
  };

  // 渲染单条消息内容
  const renderMessage = (msg) => {
    if (msg.role === 'user') {
      return <div className="whitespace-pre-wrap break-words">{msg.content}</div>;
    }

    return (
      <div className="space-y-2">
        {(msg.cache_hit || msg.route) && (
          <div className="flex flex-wrap items-center gap-2">
            {msg.cache_hit && (
              <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-amber-50 text-amber-700 border border-amber-200">
                ⚡ {msg.cache_layer === 'semantic' ? '语义缓存命中' : '来自缓存'}
              </span>
            )}
            {msg.route === 'sql' && (
              <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-blue-50 text-blue-700 border border-blue-200">
                🗄 SQL 查数
              </span>
            )}
            {msg.route === 'rag' && (
              <span className="inline-flex items-center gap-1 text-xs px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                📄 研报检索
              </span>
            )}
          </div>
        )}
        {DEMO_MASK && !msg.error && !msg.stopped ? (
          <DemoAnswer />
        ) : (
          <div className="prose prose-sm max-w-none">
            <Markdown
              remarkPlugins={[remarkGfm, [remarkEvidenceCitations, { references: msg.references || [], scope: msg.id }]]}
              rehypePlugins={[rehypeHighlight]}
              components={{
                a: ({ href, children, title }) => (
                  <a href={href} title={title} onClick={event => {
                    const prefix = `#${referenceAnchor(msg.id, 0).replace(/1$/, '')}`;
                    if (href?.startsWith(prefix) && revealReference(href.slice(1))) event.preventDefault();
                  }}>{children}</a>
                ),
              }}
            >
              {msg.content}
            </Markdown>
          </div>
        )}

        {renderImages(msg)}
        {msg.chart_json ? <ChartView option={msg.chart_json} /> : null}
        {renderReferences(msg)}
        {!DEMO_MASK && msg.content && (
          <details className="mt-2 text-xs text-gray-400">
            <summary className="cursor-pointer">原始回答与内部引用编号</summary>
            <pre className="whitespace-pre-wrap break-words">{msg.content}</pre>
          </details>
        )}
        {msg.refsMissing && (
          <div className="mt-2 text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-2 py-1">
            ⚠️ 本次未收到引用数据（流式事件可能被截断），刷新页面重试即可
          </div>
        )}

        {msg.isStreaming && !msg.content && stage && (
          <div className="flex items-center gap-2 mt-1 text-sm text-gray-500">
            <span className="inline-block w-4 h-4 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />
            <span>{STAGE_COPY[stage] || '正在处理…'}</span>
          </div>
        )}

        {msg.isStreaming && msg.content && (
          <span className="inline-flex items-center gap-1 mt-1">
            <span className="typing-dot bg-blue-500" />
            <span className="typing-dot bg-blue-500" style={{ animationDelay: '0.15s' }} />
            <span className="typing-dot bg-blue-500" style={{ animationDelay: '0.3s' }} />
          </span>
        )}
      </div>
    );
  };

  const currentMode = MODES.find(m => m.key === mode) || MODES[0];
  const healthDot = health.status === 'ok' ? 'bg-green-500' : health.status === 'down' ? 'bg-red-500' : 'bg-gray-400 animate-pulse';

  return (
    <div className="app-bg flex h-[100dvh] overflow-hidden">
      {/* 会话侧边栏（最多 5 个，独立 user_id 隔离后端记忆） */}
      {mobileSessionsOpen && (
        <button
          aria-label="关闭会话菜单"
          className="fixed inset-0 z-30 bg-slate-950/25 backdrop-blur-[1px] md:hidden"
          onClick={() => setMobileSessionsOpen(false)}
        />
      )}
      <aside className={`sidebar-panel fixed inset-y-0 left-0 z-40 flex w-[286px] shrink-0 flex-col border-r backdrop-blur-xl transition-transform duration-200 md:relative md:z-auto md:w-[252px] md:translate-x-0 ${mobileSessionsOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}`}>
        <div className="flex items-center justify-between gap-2 border-b border-slate-100 px-5 py-[19px]">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-blue-700 text-sm font-semibold text-white shadow-sm">数</div>
            <div>
              <div className="text-[13px] font-semibold tracking-wide text-slate-800">研报问数</div>
              <div className="mt-0.5 text-[10px] text-slate-400">本地分析工作区</div>
            </div>
          </div>
          <button onClick={() => setMobileSessionsOpen(false)} aria-label="关闭会话菜单" className="grid h-9 w-9 place-items-center rounded-lg text-slate-400 hover:bg-slate-100 md:hidden">✕</button>
        </div>
        <div className="px-4 pb-3 pt-5">
          <div className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-[.16em] text-slate-400">工作区</div>
          <button
            onClick={newSession}
            disabled={isLoading}
            className="flex w-full items-center justify-center gap-2 rounded-xl border border-blue-700 bg-blue-700 px-3 py-2.5 text-xs font-medium text-white shadow-sm transition hover:bg-blue-800 disabled:opacity-50"
            title="新建会话（最多 5 个）"
          >
            <span className="text-base leading-none">＋</span> 新对话
          </button>
        </div>
        <div className="flex-1 space-y-1 overflow-y-auto px-3 py-2">
          <div className="mb-2 px-2 text-[10px] font-semibold uppercase tracking-[.16em] text-slate-400">最近对话</div>
          {sessions.map(s => (
            <div
              key={s.id}
              onClick={() => { setActiveId(s.id); setStage(null); setMobileSessionsOpen(false); }}
              className={`group flex cursor-pointer items-center gap-2 rounded-xl px-3 py-3 transition ${s.id === (activeSession?.id) ? 'bg-blue-50 text-blue-800 ring-1 ring-blue-100' : 'text-slate-600 hover:bg-slate-50'} ${isLoading ? 'pointer-events-none opacity-60' : ''}`}
              title={`${s.messages.length} 条消息`}
            >
              <span className="grid h-7 w-7 shrink-0 place-items-center rounded-lg bg-white text-xs text-slate-400 shadow-sm">↗</span>
              <span className="flex-1 truncate text-xs">{s.title}</span>
              <button
                onClick={(e) => { e.stopPropagation(); deleteSession(s.id); }}
                className="rounded px-1 text-xs text-slate-400 opacity-0 hover:text-red-500 group-hover:opacity-100"
                title="删除会话"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
        <div className="border-t border-slate-100 p-4 text-[10px] text-slate-400">
          <div className="flex items-center justify-between"><span>会话空间</span><span>{sessions.length}/{MAX_SESSIONS}</span></div>
          {sessionHint && <div className="mt-1 text-orange-500">已达到会话上限</div>}
        </div>
      </aside>

      <main className="chat-column mx-auto flex min-w-0 flex-1 flex-col px-0 md:px-7">
        {/* 头部 */}
        <header className="flex shrink-0 items-center justify-between gap-3 border-b border-slate-200/70 px-4 py-3 md:px-0 md:py-[18px]">
          <div className="flex min-w-0 items-center gap-3">
            <button onClick={() => setMobileSessionsOpen(true)} aria-label="打开会话菜单" className="grid h-9 w-9 shrink-0 place-items-center rounded-xl border border-slate-200 bg-white text-slate-600 shadow-sm md:hidden">
              <span className="text-lg leading-none">☰</span>
            </button>
            <div className="min-w-0">
              <h1 className="text-[15px] font-semibold leading-tight tracking-wide text-slate-800">智能问数助手</h1>
              <div className="mt-1 flex items-center gap-1.5 text-[11px] text-slate-500" title={health.collection ? `向量集合: ${health.collection}` : ''}>
                <span className={`inline-block w-1.5 h-1.5 rounded-full ${healthDot}`} />
                {health.status === 'ok' ? '后端在线' : health.status === 'down' ? '后端离线' : '正在连接服务…'}
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {DEMO_MASK && (
              <span className="whitespace-nowrap rounded-lg border border-amber-200 bg-amber-50 px-2 py-1 text-[10px] text-amber-700" title="演示模式：答案与引用内容已按数据版权脱敏，界面结构保持真实">
                演示模式 · 回答已隐藏
              </span>
            )}
            <button
              onClick={clearHistory}
              disabled={isLoading}
              className={`rounded-lg border px-3 py-2 text-[11px] transition-colors ${
                confirmClear ? 'border-red-500 bg-red-500 text-white' : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-50'
              }`}
              title="清空当前会话"
            >
              {confirmClear ? '确认清空？' : '🗑 清空'}
            </button>
          </div>
        </header>

        {/* 模式说明条 */}
        <div className="flex shrink-0 items-center justify-between px-4 pt-3 text-xs text-slate-400 md:px-0">
          <span className={`rounded-lg px-2.5 py-1 font-medium ${currentMode.badge}`}>{currentMode.label}</span>
          {messages.length > 0 && <span>{Math.ceil(messages.length / 2)} 轮对话</span>}
        </div>

        {/* 消息列表 */}
        <div className="messages-scroll flex-1 space-y-5 overflow-y-auto px-4 py-5 md:px-1 md:py-7">
          {messages.length === 0 && (
            <div className="flex h-full min-h-[420px] flex-col items-center justify-center px-3 pb-8 text-center">
              <div className="mb-6 grid h-14 w-14 place-items-center rounded-2xl border border-blue-100 bg-white text-xl font-semibold text-blue-700 shadow-[0_8px_28px_rgba(37,83,153,.09)]">数</div>
              <div className="text-[10px] font-semibold uppercase tracking-[.22em] text-blue-700">Research intelligence</div>
              <p className="mt-3 text-2xl font-semibold tracking-tight text-slate-800 md:text-[28px]">让研报数据，清晰可查</p>
              <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">用自然语言查询财务数据、对比业务指标，并查看答案对应的研报证据。</p>
              <div className="mt-8 grid w-full max-w-[650px] grid-cols-1 gap-3 text-left sm:grid-cols-2">
                {(SUGGESTIONS[mode] || []).map((s, idx) => (
                  <button
                    key={idx}
                    onClick={() => sendMessage(s.q)}
                    disabled={isLoading}
                    className="group flex min-h-[76px] items-center gap-3 rounded-2xl border border-slate-200/90 bg-white/80 px-4 py-3 text-left text-sm text-slate-600 shadow-[0_3px_12px_rgba(25,43,75,.025)] transition hover:-translate-y-0.5 hover:border-blue-200 hover:bg-white hover:shadow-md disabled:opacity-50"
                  >
                    <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-slate-50 text-base group-hover:bg-blue-50">{s.icon}</span>
                    <span className="leading-5">{s.q}</span>
                    <span className="ml-auto text-slate-300 group-hover:text-blue-500">↗</span>
                  </button>
                ))}
              </div>
              <div className="mt-7 flex flex-wrap justify-center gap-x-5 gap-y-2 text-[10px] text-slate-400">
                <span>⌕ 研报检索</span><span>▤ 财务数据</span><span>↗ 来源可追溯</span>
              </div>
            </div>
          )}

          {messages.map((msg, idx) => (
            <div key={msg.id || idx} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div className={`message-row flex max-w-[88%] gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}>
                {/* 头像 */}
                <div className={`mt-1 grid h-8 w-8 shrink-0 place-items-center rounded-xl text-[11px] font-semibold ${
                  msg.role === 'user' ? 'bg-blue-100 text-blue-800' : 'border border-slate-200 bg-white text-slate-600 shadow-sm'
                }`}>
                  {msg.role === 'user' ? '我' : '数'}
                </div>
                <div className="min-w-0">
                  <div className={`rounded-2xl px-4 py-3 md:px-5 md:py-4 ${
                    msg.role === 'user'
                      ? 'message-user text-white'
                      : 'message-answer border bg-white text-slate-800'
                  }`}>
                    {renderMessage(msg)}
                  </div>

                  {/* 消息操作栏 */}
                  {msg.role === 'user' ? (
                    <div className="flex justify-end mt-1 pr-1">
                      <span className="text-[10px] text-gray-400">{formatTime(msg.ts)}</span>
                    </div>
                  ) : (
                    !msg.isStreaming && (
                      <div className="flex items-center gap-2 mt-1 px-1">
                        <span className="text-[10px] text-gray-400">{formatTime(msg.ts)}</span>
                        <button
                          onClick={() => copyText(msg.id, msg.content)}
                          className="text-[11px] text-gray-400 hover:text-gray-600"
                          title="复制回答"
                        >
                          {copiedId === msg.id ? '✓ 已复制' : '📋 复制'}
                        </button>
                        {msg.error && msg.question && (
                          <button
                            onClick={() => sendMessage(msg.question)}
                            className="text-[11px] text-blue-500 hover:text-blue-600"
                          >
                            🔄 重试
                          </button>
                        )}
                      </div>
                    )
                  )}
                </div>
              </div>
            </div>
          ))}
          <div ref={messagesEndRef} />
        </div>

        {/* 输入区 */}
        <div className="composer-area shrink-0 border-t border-slate-200/70 px-4 pb-4 pt-3 md:px-0">
          <div className="composer-shell flex items-end gap-2 rounded-2xl p-2">
            <textarea
              ref={taRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="输入财务或研报问题…"
              className="max-h-40 min-h-10 flex-1 resize-none bg-transparent px-3 py-2.5 text-sm leading-5 text-slate-700 placeholder:text-slate-400 focus:outline-none"
              rows={1}
            />
            {isLoading ? (
              <button
                onClick={stopGeneration}
                className="shrink-0 rounded-xl bg-red-500 px-4 py-2.5 text-xs font-medium text-white hover:bg-red-600"
              >
                ⏹ 停止
              </button>
            ) : (
              <button
                onClick={() => sendMessage()}
                disabled={!input.trim()}
                className={`shrink-0 rounded-xl px-4 py-2.5 text-xs font-medium transition-colors ${
                  !input.trim()
                    ? 'cursor-not-allowed bg-slate-100 text-slate-400'
                    : 'bg-blue-700 text-white shadow-sm hover:bg-blue-800'
                }`}
              >
                发送
              </button>
            )}
          </div>
          <div className="mt-2 px-1 text-center text-[10px] text-slate-400">
            {isLoading
              ? ((stage ? (STAGE_COPY[stage] || '正在处理…') : '正在生成') + '，点击「停止」可中断…')
              : (currentMode.label + '：' + currentMode.desc)}
          </div>
        </div>
      </main>

      {/* 图片预览弹窗 */}
      {previewImage && (
        <div
          className="fixed inset-0 bg-black/70 z-50 flex items-center justify-center p-4"
          onClick={() => setPreviewImage(null)}
        >
          <img src={previewImage} alt="预览" className="max-w-full max-h-full rounded-lg shadow-2xl" />
          <button
            className="absolute top-4 right-4 w-9 h-9 rounded-full bg-white/20 hover:bg-white/40 text-white text-lg"
            onClick={() => setPreviewImage(null)}
          >
            ✕
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
