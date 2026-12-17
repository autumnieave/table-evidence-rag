const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { chromium } = require(process.env.LOCAL_QA_PLAYWRIGHT || 'playwright');

async function main() {
  const prepared = path.resolve(process.argv[2]);
  const frontend = process.argv[3] || 'http://localhost:5173';
  const fixture = JSON.parse(fs.readFileSync(path.join(prepared, '演示任务与历史回答.json'), 'utf8'));
  const output = path.join(prepared, 'replay/browser');
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({
    executablePath: process.env.LOCAL_QA_BROWSER,
    headless: true,
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 1050 } });
    const page = await context.newPage();
    const errors = [];
    const requests = [];
    const responses = [];
    const blocked = [];
    let releaseRequest;
    let requestArrived;
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (new URL(request.url()).pathname === '/chat/stream') {
        requests.push(request.postDataJSON());
      }
    });
    page.on('response', response => {
      if (new URL(response.url()).pathname === '/chat/stream') {
        responses.push({
          status: response.status(),
          contentType: response.headers()['content-type'],
          deliveryMode: response.headers()['x-delivery-mode'],
        });
      }
    });
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (['localhost', '127.0.0.1'].includes(url.hostname) && url.pathname === '/chat/stream') {
        await new Promise(resolve => {
          releaseRequest = resolve;
          requestArrived();
        });
      }
      if (!['http:', 'https:'].includes(url.protocol)
        || ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)) return route.continue();
      blocked.push(url.href);
      return route.abort();
    });
    await page.goto(frontend);
    await page.getByText('后端在线', { exact: true }).waitFor();
    const send = async question => {
      const waitingRequest = new Promise(resolve => { requestArrived = resolve; });
      await page.locator('textarea').fill(question);
      await page.getByRole('button', { name: '发送', exact: true }).click();
      await waitingRequest;
      await page.getByRole('button', { name: '⏹ 停止', exact: true }).waitFor();
      assert.equal(await page.getByRole('button', { name: '🗑 清空', exact: true }).isDisabled(), true);
      releaseRequest();
      await page.getByRole('button', { name: '发送', exact: true }).waitFor({ timeout: 60000 });
    };
    for (const [index, scenario] of fixture.cases.entries()) {
      if (index) await page.getByRole('button', { name: '＋ 新对话', exact: true }).click();
      for (const question of scenario.questions) await send(question);
      const displayed = await page.locator('body').innerText();
      assert.ok(!displayed.includes('❌ 请求失败'));
      assert.ok(!displayed.includes('SAVED_ANSWER_REPLAY_NO_VECTOR_SEARCH'));
      if (scenario.category === 'single_table') {
        assert.ok(displayed.includes('12.54%'));
        const citation = page.locator('a[href^="#citation-"]').first();
        assert.match(await citation.innerText(), /^〔\d+〕$/u);
        const anchor = (await citation.getAttribute('href')).slice(1);
        await citation.click();
        await page.locator(`[id="${anchor}"]`).waitFor({ state: 'visible' });
        const parent = page.locator(`[id="${anchor}"]`).locator('summary')
          .filter({ hasText: '展开原表（扩展核查材料）' });
        assert.equal(await parent.count(), 1);
        await parent.click();
        assert.ok(await page.locator(`[id="${anchor}"] table`).count() > 0);
        await page.screenshot({ path: path.join(output, 'single_table_sources.png'), fullPage: true });
      }
      if (scenario.category === 'cross_period') {
        assert.ok(displayed.includes('2018Q1') && displayed.includes('2025Q1') && displayed.includes('-2.01'));
      }
      if (scenario.category === 'multi_turn') {
        assert.ok(displayed.includes('957253200.00'));
        assert.equal(requests.at(-1).user_id, requests.at(-2).user_id);
        const previousUser = requests.at(-1).user_id;
        await page.screenshot({ path: path.join(output, 'multi_turn.png'), fullPage: true });
        await page.getByRole('button', { name: '🗑 清空', exact: true }).click();
        await page.getByRole('button', { name: '确认清空？', exact: true }).click();
        assert.equal(await page.getByRole('button', { name: '📋 复制', exact: true }).count(), 0);
        await send(scenario.questions[1]);
        assert.notEqual(requests.at(-1).user_id, previousUser);
        assert.ok((await page.locator('body').innerText()).includes('【离线回放提示】新会话未提供公司'));
        await page.reload();
        const sessions = await page.evaluate(() => JSON.parse(localStorage.getItem('chatSessionsV2')));
        assert.ok(sessions.some(session => session.userId === requests.at(-1).user_id));
        assert.ok(!sessions.some(session => session.userId === previousUser));
      }
      if (scenario.category === 'insufficient_evidence') {
        assert.ok(displayed.includes('无法列出') && displayed.includes('实际成交单价'));
        await page.screenshot({ path: path.join(output, 'insufficient_evidence.png'), fullPage: true });
      }
    }
    assert.equal(requests.length, 6);
    assert.ok(requests.every(request => request.mode === 'agent'));
    assert.equal(responses.length, requests.length);
    assert.ok(responses.every(response => response.status === 200
      && response.contentType.includes('text/event-stream')
      && response.deliveryMode === 'saved-answer-replay'));
    assert.deepEqual(errors, []);
    const result = {
      mode: fixture.mode, real_api_sse_transport: true, api_turns: requests.length,
      four_existing_scenarios_rendered: true, short_citation_and_parent_table_opened: true,
      same_conversation_same_user: true, clear_rotates_user_and_persists: true,
      reset_orphan_response_is_synthetic: true, backend_model_state_not_validated: true,
      model_calls: 0, javascript_errors: errors, blocked_external_assets: blocked,
      requests, responses,
    };
    fs.writeFileSync(path.join(output, '验收结果.json'), JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
