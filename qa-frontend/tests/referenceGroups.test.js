import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { referenceAnchor, remarkEvidenceCitations, revealReference, splitReferenceEntries } from '../src/referenceGroups.js';

test('exact evidence IDs keep original indices and distinguish E1 from E10', () => {
  const references = [
    { evidence_id: 'Rabcdef123456-E1' },
    { evidence_id: 'Rabcdef123456-E10' },
    { evidence_id: 'Rother1234567-E1' },
  ];
  const { used, other } = splitReferenceEntries('原文12% [Rabcdef123456-E10]。', references);
  assert.deepEqual(used.map(entry => entry.index), [1]);
  assert.deepEqual(other.map(entry => entry.index), [0, 2]);
  assert.equal(used[0].reference, references[1]);
});

test('missing identifiers and answers with no citations retain accessible materials', () => {
  const references = [{ paper_path: '甲.md' }, { evidence_id: 'E1' }];
  assert.equal(splitReferenceEntries('证据不足，无法回答。', references).other.length, 2);
  assert.equal(splitReferenceEntries('', []).used.length, 0);
  assert.equal(splitReferenceEntries('原值[E1]', references).used[0].index, 1);
});

test('regex punctuation is escaped and text mentioning a larger ID is not a match', () => {
  const references = [{ evidence_id: 'R.a-E1' }];
  assert.equal(splitReferenceEntries('[Rxa-E1]', references).used.length, 0);
  assert.equal(splitReferenceEntries('[R.a-E1-extra]', references).used.length, 0);
  assert.equal(splitReferenceEntries('[R.a-E1]', references).used.length, 1);
});

test('Markdown displays short citations with exact reference indices and preserves raw data', () => {
  const content = '**利润12%** [Rabcdef123456-E10] [Rabcdef123456-E1]';
  const references = [{ evidence_id: 'Rabcdef123456-E1' }, { evidence_id: 'Rabcdef123456-E10' }];
  const before = JSON.stringify({ content, references });
  const html = renderToStaticMarkup(createElement(Markdown, {
    remarkPlugins: [remarkGfm, [remarkEvidenceCitations, { references, scope: 'turn-2' }]],
    children: content,
  }));
  assert.match(html, /<strong>利润12%<\/strong>/u);
  assert.ok(html.includes('href="#citation-turn-2-2">〔2〕</a>'));
  assert.ok(html.includes('href="#citation-turn-2-1">〔1〕</a>'));
  assert.equal(JSON.stringify({ content, references }), before);
  assert.notEqual(referenceAnchor('turn-1', 0), referenceAnchor('turn-2', 0));
});

test('code and existing links are preserved and unresolved evidence never gets a false source', () => {
  const html = renderToStaticMarkup(createElement(Markdown, {
    remarkPlugins: [[remarkEvidenceCitations, { references: [{ evidence_id: 'E1' }], scope: 'turn' }]],
    children: '`[E1]`\n\n```text\n[E1]\n```\n\n[[E1]](https://example.com) [Rabcdef123456-E9] [7]',
  }));
  assert.ok(html.includes('<code>[E1]</code>'));
  assert.ok(html.includes('[E1]</a>'));
  assert.ok(html.includes('〔来源待核验〕'));
  assert.ok(html.includes('[7]'));
  assert.ok(!html.includes('#citation-'));
});

test('clicking a citation opens all folded source parents and focuses its own source', () => {
  const outer = { tagName: 'DETAILS', open: false, parentElement: null };
  const inner = { tagName: 'DETAILS', open: false, parentElement: outer };
  const calls = [];
  const target = {
    parentElement: inner,
    scrollIntoView: options => calls.push(['scroll', options]),
    focus: options => calls.push(['focus', options]),
  };
  const documentRoot = { getElementById: id => id === 'citation-turn-1' ? target : null };
  assert.equal(revealReference('citation-missing-1', documentRoot), false);
  assert.equal(revealReference('citation-turn-1', documentRoot), true);
  assert.equal(outer.open && inner.open, true);
  assert.deepEqual(calls.map(call => call[0]), ['scroll', 'focus']);
});
