export function splitReferenceEntries(content, references) {
  const used = [];
  const other = [];
  for (const [index, reference] of (references || []).entries()) {
    const identifier = reference.evidence_id;
    const escaped = typeof identifier === 'string' && identifier
      ? identifier.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      : null;
    const cited = escaped !== null
      && new RegExp(`(^|[^\\w-])${escaped}(?![\\w-])`, 'u').test(content || '');
    (cited ? used : other).push({ reference, index });
  }
  return { used, other };
}

export function referenceAnchor(scope, index) {
  return `citation-${encodeURIComponent(String(scope))}-${index + 1}`;
}

export function remarkEvidenceCitations({ references = [], scope = 'answer' } = {}) {
  const indices = new Map();
  references.forEach((reference, index) => {
    if (reference.evidence_id && !indices.has(reference.evidence_id)) {
      indices.set(reference.evidence_id, index);
    }
  });
  const transform = node => {
    if (['link', 'linkReference', 'code', 'inlineCode', 'html', 'image', 'imageReference'].includes(node.type)) return;
    if (!node.children) return;
    node.children = node.children.flatMap(child => {
      if (child.type !== 'text') {
        transform(child);
        return [child];
      }
      const parts = [];
      let offset = 0;
      for (const match of child.value.matchAll(/\[([^\]\s]+)\]/gu)) {
        const identifier = match[1];
        const index = indices.get(identifier);
        if (index === undefined && !/^(?:R[a-f0-9]{12}-)?E\d+$/u.test(identifier)) continue;
        if (match.index > offset) parts.push({ type: 'text', value: child.value.slice(offset, match.index) });
        parts.push(index === undefined
          ? { type: 'text', value: '〔来源待核验〕' }
          : {
            type: 'link',
            url: `#${referenceAnchor(scope, index)}`,
            children: [{ type: 'text', value: `〔${index + 1}〕` }],
          });
        offset = match.index + match[0].length;
      }
      if (!parts.length) return [child];
      if (offset < child.value.length) parts.push({ type: 'text', value: child.value.slice(offset) });
      return parts;
    });
  };
  return transform;
}

export function revealReference(anchor, documentRoot = document) {
  const target = documentRoot.getElementById(anchor);
  if (!target) return false;
  for (let parent = target.parentElement; parent; parent = parent.parentElement) {
    if (parent.tagName === 'DETAILS') parent.open = true;
  }
  target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  target.focus({ preventScroll: true });
  return true;
}
