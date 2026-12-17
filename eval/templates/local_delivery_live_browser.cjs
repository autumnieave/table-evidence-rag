const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

function citationSummary(records) {
  const labels = records.flatMap(record => record.citation_labels);
  return {
    citation_count: labels.length,
    citations_short: labels.length ? labels.every(label => /^〔\d+〕$/u.test(label)) : null,
  };
}

function validateRequiredReportEvidence(taskId, record, references) {
  const expectedTitle = {
    NEW01: '华润融合顺利推进，创新研发价值重估',
    NEW09: '中医药健康引领者，长期发展韧性强',
  }[taskId];
  if (!expectedTitle) return;
  assert.ok(references?.length, 'required_report_references_missing');
  assert.ok(record.citation_labels?.length, 'required_report_citation_links_missing');
  assert.equal(record.source_opened, true, 'required_report_source_not_opened');
  assert.ok(record.opened_source_text?.includes(expectedTitle),
    'opened_source_does_not_match_question_report');
}

function parseSSE(raw) {
  const events = raw.split(/\r?\n/u).filter(line => line.startsWith('data: '))
    .map(line => line.slice(6)).filter(line => line !== '[DONE]').map(line => JSON.parse(line));
  let content = '';
  let meta = null;
  for (const event of events) {
    if (event.type === 'final') content = '';
    if (event.type === 'content') content += event.text;
    if (event.type === 'meta') meta = event;
  }
  return { events, content, meta, errors: events.filter(event => event.type === 'error') };
}

async function main() {
  const { chromium } = require(process.env.LOCAL_QA_PLAYWRIGHT || 'playwright');
  const output = path.resolve(process.argv[2]);
  const frontend = process.argv[3];
  const approval = JSON.parse(fs.readFileSync(path.join(output, '批准与执行冻结.json'), 'utf8'));
  const clarificationScope = approval.authorization === 'local_clarification_sse_20261208';
  const candidateScope = ['local_candidate_a1_j2_20261216',
    'local_candidate_source_recheck_20261216'].includes(approval.authorization);
  const expectedTurns = approval.schedule.length;
  const expectedMode = `live-budgeted-${expectedTurns}-turns`;
  const directory = path.join(output, 'browser');
  fs.mkdirSync(directory, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.LOCAL_QA_BROWSER, headless: true });
  const records = [];
  const errors = [];
  const blocked = [];
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 1050 } });
    const page = await context.newPage();
    let requestArrived;
    let releaseRequest;
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.pathname === '/chat/stream') {
        await new Promise(resolve => {
          releaseRequest = resolve;
          requestArrived();
        });
      }
      if (['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)) return route.continue();
      blocked.push(url.href);
      return route.abort();
    });
    await page.goto(frontend);
    await page.getByText('后端在线', { exact: true }).waitFor();
    let previousGroup = null;
    for (const [index, item] of approval.schedule.entries()) {
      if (item.reset_followup) {
        await page.getByRole('button', { name: '🗑 清空', exact: true }).click();
        await page.getByRole('button', { name: '确认清空？', exact: true }).click();
      } else if (previousGroup && item.session_group !== previousGroup) {
        await page.getByRole('button', { name: '＋ 新对话', exact: true }).click();
      }
      previousGroup = item.session_group;
      const pending = new Promise(resolve => { requestArrived = resolve; });
      const responsePromise = page.waitForResponse(
        response => new URL(response.url()).pathname === '/chat/stream',
        { timeout: 360000 },
      );
      const started = Date.now();
      await page.locator('textarea').fill(item.question);
      await page.getByRole('button', { name: '发送', exact: true }).click();
      await pending;
      const clearDisabled = await page.getByRole('button', { name: '🗑 清空', exact: true }).isDisabled();
      releaseRequest();
      const response = await responsePromise;
      const raw = (await response.body()).toString('utf8');
      await page.getByRole('button', { name: '发送', exact: true }).waitFor({ timeout: 360000 });
      const parsed = response.status() === 200 ? parseSSE(raw) : { content: '', errors: [raw], events: [] };
      const currentAnswer = page.locator('div.flex.justify-start').filter({
        has: page.locator('div.prose'),
      }).last();
      const citationLinks = currentAnswer.locator('a[href^="#citation-"]');
      const record = {
        sequence: index + 1, task_id: item.task_id, turn: item.turn,
        reset_followup: item.reset_followup, request: response.request().postDataJSON(),
        http_status: response.status(), content_type: response.headers()['content-type'],
        runtime_id: response.headers()['x-benchmark-runtime'],
        local_profile: response.headers()['x-local-profile'],
        local_planner: response.headers()['x-local-planner'],
        delivery_mode: response.headers()['x-delivery-mode'],
        trace_id: response.headers()['x-trace-id'],
        elapsed_seconds: (Date.now() - started) / 1000, raw_sse: raw,
        response: parsed, clear_disabled_during_request: clearDisabled,
        citation_labels: await citationLinks.allTextContents(),
        source_opened: false, parent_table_opened: false,
      };
      if (candidateScope && item.task_id === 'NEW01' && record.citation_labels.length) {
        const citation = citationLinks.first();
        const anchor = (await citation.getAttribute('href')).slice(1);
        await citation.click();
        const source = page.locator(`[id="${anchor}"]`);
        record.source_opened = await source.isVisible();
        record.opened_source_text = await source.innerText();
        record.expected_source_title = '华润融合顺利推进，创新研发价值重估';
        const parent = source.locator('summary').filter({ hasText: '展开原表（扩展核查材料）' });
        if (await parent.count()) {
          await parent.first().click();
          record.parent_table_opened = await source.locator('table').count() > 0;
        }
      }
      if (candidateScope && item.task_id === 'NEW09' && record.citation_labels.length) {
        const citation = citationLinks.first();
        const anchor = (await citation.getAttribute('href')).slice(1);
        await citation.click();
        const source = page.locator(`[id="${anchor}"]`);
        record.source_opened = await source.isVisible();
        record.opened_source_text = await source.innerText();
        record.expected_source_title = '中医药健康引领者，长期发展韧性强';
      }
      record.displayed_text = await page.locator('body').innerText();
      if (clarificationScope && index === 0) {
        const requests = path.join(output, 'capture', 'provider_requests');
        record.provider_requests_after_first_turn = fs.existsSync(requests)
          ? fs.readdirSync(requests).filter(name => name.endsWith('.json')).length : 0;
        record.tool_inputs_after_first_turn = fs.readdirSync(path.join(output, 'capture'))
          .filter(name => name.endsWith('_input.json')).length;
      }
      records.push(record);
      const stem = `turn_${String(index + 1).padStart(2, '0')}`;
      fs.writeFileSync(path.join(directory, stem + '.json'), JSON.stringify(record, null, 2) + '\n');
      await page.screenshot({ path: path.join(directory, stem + '.png'), fullPage: true });
      console.log(JSON.stringify({
        sequence: record.sequence, task: record.task_id, reset: record.reset_followup,
        http_status: record.http_status, sse_errors: parsed.errors.length,
        elapsed_seconds: record.elapsed_seconds,
      }));
      if (record.http_status !== 200 || parsed.errors.length
          || !parsed.events.some(event => event.type === 'done')) {
        throw new Error('delivery_turn_failed_preserved_without_retry');
      }
      if (candidateScope) validateRequiredReportEvidence(
        item.task_id, record, parsed.meta?.references,
      );
      if (clarificationScope && index === 0) {
        assert.equal(record.http_status, 200);
        assert.equal(parsed.errors.length, 0);
        assert.equal(record.provider_requests_after_first_turn, 0);
        assert.equal(record.tool_inputs_after_first_turn, 0);
        assert.ok(['公司全称或股票代码', '财务指标', '比较基期年份'].every(term => parsed.content.includes(term)));
      }
    }
    const result = {
      mode: 'live_model_sse_local_acceptance', api_turns: records.length,
      http_200: records.filter(record => record.http_status === 200).length,
      no_sse_errors: records.every(record => !record.response.errors.length),
      all_streams_done: records.every(record => record.response.events.some(event => event.type === 'done')),
      cache_misses: records.filter(record => record.response.meta?.cache_hit === false).length,
      live_runtime_verified: records.every(record => record.delivery_mode === expectedMode
        && record.runtime_id === records[0].runtime_id),
      same_user_multiturn: approval.schedule.every((item, index) => {
        const previous = approval.schedule.findIndex(
          earlier => earlier.session_group === item.session_group,
        );
        return records[index].request.user_id === records[previous].request.user_id;
      }),
      clear_changed_user: clarificationScope || candidateScope
        ? null : records[3].request.user_id !== records[4].request.user_id,
      candidate_runtime_verified: candidateScope ? records.every(record =>
        record.local_profile === 'a1_j2' && record.local_planner === 'LangGraphPlanner') : null,
      task_sessions_isolated: approval.schedule.every((item, index) => approval.schedule.every(
        (other, otherIndex) => item.session_group === other.session_group
          || records[index].request.user_id !== records[otherIndex].request.user_id,
      )),
      clarification_first_turn_no_provider: clarificationScope
        ? records[0].provider_requests_after_first_turn === 0 : null,
      clear_disabled_during_request: records.every(record => record.clear_disabled_during_request),
      first_source_opened: records[0].source_opened,
      first_parent_table_opened: records[0].parent_table_opened,
      ...citationSummary(records),
      javascript_errors: errors, blocked_external_assets: blocked,
      answers_require_saved_trace_audit: true, not_statistical_task_accuracy: true,
    };
    fs.writeFileSync(path.join(directory, '接线验收结果.json'), JSON.stringify(result, null, 2) + '\n');
    assert.equal(records.length, expectedTurns);
    assert.equal(result.http_200, expectedTurns);
    assert.equal(result.cache_misses, expectedTurns);
    assert.equal(result.live_runtime_verified, true);
    assert.equal(result.same_user_multiturn, true);
    if (!clarificationScope && !candidateScope) assert.equal(result.clear_changed_user, true);
    if (candidateScope) assert.equal(result.candidate_runtime_verified, true);
    assert.equal(result.task_sessions_isolated, true);
    assert.equal(result.no_sse_errors, true);
    assert.equal(result.all_streams_done, true);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

module.exports = { citationSummary, validateRequiredReportEvidence };

if (require.main === module) {
  main().catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
