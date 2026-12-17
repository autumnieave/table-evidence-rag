import assert from 'node:assert/strict';
import test from 'node:test';

import browserAcceptance from '../../eval/templates/local_delivery_live_browser.cjs';

test('没有任何引用时不再把短引用验收记为通过', () => {
  assert.deepEqual(browserAcceptance.citationSummary([
    { citation_labels: [] }, { citation_labels: [] },
  ]), { citation_count: 0, citations_short: null });
});

test('已有引用按实际数量和标签格式验收，允许纯SQL轮没有研报引用', () => {
  assert.deepEqual(browserAcceptance.citationSummary([
    { citation_labels: ['〔1〕', '〔2〕'] }, { citation_labels: [] },
  ]), { citation_count: 2, citations_short: true });
  assert.deepEqual(browserAcceptance.citationSummary([
    { citation_labels: ['Rabcdef-E1'] },
  ]), { citation_count: 1, citations_short: false });
});

test('NEW01和NEW09只接受各自指定报告中实际打开的引用', () => {
  assert.doesNotThrow(() => browserAcceptance.validateRequiredReportEvidence(
    'NEW01',
    { citation_labels: ['〔1〕'], source_opened: true,
      opened_source_text: '华润融合顺利推进，创新研发价值重估.md 原表' },
    [{ evidence_id: 'R1-E1' }],
  ));
  assert.throws(() => browserAcceptance.validateRequiredReportEvidence(
    'NEW01',
    { citation_labels: ['〔1〕'], source_opened: true,
      opened_source_text: '中医药健康引领者，长期发展韧性强.md' },
    [{ evidence_id: 'R2-E1' }],
  ), /opened_source_does_not_match_question_report/u);
  assert.doesNotThrow(() => browserAcceptance.validateRequiredReportEvidence(
    'NEW35',
    { citation_labels: [], source_opened: false }, [],
  ));
});

test('指定研报题缺少引用或没有打开来源时阻断验收', () => {
  assert.throws(() => browserAcceptance.validateRequiredReportEvidence(
    'NEW09',
    { citation_labels: [], source_opened: false }, [],
  ), /required_report_references_missing/u);
});
