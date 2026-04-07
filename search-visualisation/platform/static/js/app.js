/**
 * Legal GraphRAG — Frontend Application
 *
 * Handles query submission, graph rendering (vis-network),
 * node detail inspection, LLM response display, and
 * Answer-to-Source Attribution (XAI).
 */

// ============================================================
// Constants
// ============================================================

const NODE_COLORS = {
  fact:           { bg: "#00b894", border: "#00a381", font: "#fff" },
  rule:           { bg: "#6c5ce7", border: "#5b4cc7", font: "#fff" },
  issue:          { bg: "#fdcb6e", border: "#e0b045", font: "#1a1d27" },
  interpretation: { bg: "#74b9ff", border: "#5a9fe6", font: "#1a1d27" },
  application:    { bg: "#fd79a8", border: "#e05a8a", font: "#fff" },
  conclusion:     { bg: "#636e72", border: "#4a5356", font: "#fff" },
  // LawNode types (GDPR)
  Act:            { bg: "#e17055", border: "#c9604a", font: "#fff" },
  Chapter:        { bg: "#e17055", border: "#c9604a", font: "#fff" },
  Section:        { bg: "#e17055", border: "#c9604a", font: "#fff" },
  Article:        { bg: "#e17055", border: "#c9604a", font: "#fff" },
  // LawNode types (Non-GDPR)
  Directive:      { bg: "#d35400", border: "#b34700", font: "#fff" },
  "Case Law":     { bg: "#d35400", border: "#b34700", font: "#fff" },
  "National Law": { bg: "#d35400", border: "#b34700", font: "#fff" },
  Guidance:       { bg: "#d35400", border: "#b34700", font: "#fff" },
  Other:          { bg: "#d35400", border: "#b34700", font: "#fff" },
  case_master:    { bg: "#2d3436", border: "#1e2426", font: "#fff" },
};
const DEFAULT_COLOR = { bg: "#b2bec3", border: "#95a5a6", font: "#1a1d27" };

const NODE_SHAPES = {
  fact:           "dot",
  rule:           "diamond",
  issue:          "triangle",
  interpretation: "square",
  application:    "triangleDown",
  conclusion:     "hexagon",
  Act:            "star",
  Chapter:        "star",
  Section:        "star",
  Article:        "star",
  Directive:      "star",
  "Case Law":     "star",
  "National Law": "star",
  Guidance:       "star",
  Other:          "star",
  case_master:    "hexagon",
};

// ============================================================
// State
// ============================================================

let network = null;      // vis-network instance
let nodesDataset = null;  // vis.DataSet
let edgesDataset = null;
let rawNodes = [];        // raw API response nodes (all context nodes now in graph)
let rawEdges = [];        // raw API response edges (kept for filtering)
let rawPaths = [];        // raw API response paths (exact reasoning paths)
let lastStrategyUsed = ""; // track the strategy for mini-graph filtering
let nodeIndex = {};       // title → [uuid, ...] mapping for attribution

// Node type filter state: which types are currently visible
const GDPR_LAW_TYPES = ["Act", "Chapter", "Section", "Article"];
const NON_GDPR_LAW_TYPES = ["Directive", "Case Law", "National Law", "Guidance", "Other"];
let hiddenTypes = new Set();  // set of type strings currently hidden

// ============================================================
// Answer-to-Source Attribution (XAI)
// ============================================================

/**
 * Mapping from IRAC type names to their short-form prefixes.
 * The LLM may write "Fact 92" but the node title is "F92".
 */
const TYPE_PREFIX_MAP = {
  fact:           ["F"],
  rule:           ["R"],
  issue:          ["IS"],
  interpretation: ["INT"],
  application:    ["APP"],
  conclusion:     ["C", "CONC"],
};

// Reverse map: prefix → type name (for matching "Fact 92" in LLM text)
const TYPE_NAME_VARIANTS = {
  fact:           ["fact"],
  rule:           ["rule"],
  issue:          ["issue"],
  interpretation: ["interpretation", "interp"],
  application:    ["application", "app"],
  conclusion:     ["conclusion", "conc"],
};

/**
 * Build an index mapping node titles (and common abbreviations) to UUIDs.
 * This enables deterministic matching of LLM response text to graph nodes.
 *
 * Indexed patterns:
 *  1. Full title (lowercase)
 *  2. Short ID extracted from title (e.g. "F19" from "F19 — description")
 *  3. Raw title if it looks like a short ID
 *  4. All embedded short IDs in the title
 *  5. Natural language forms: "Fact 19", "Rule 13", "Issue 1", etc.
 *  6. LawNode patterns: "Article 6", "Section 12"
 */
function buildNodeTitleIndex(nodes) {
  nodeIndex = {};

  function addToIndex(key, uuid) {
    const k = key.toLowerCase();
    if (!nodeIndex[k]) nodeIndex[k] = [];
    if (!nodeIndex[k].includes(uuid)) nodeIndex[k].push(uuid);
  }

  for (const n of nodes) {
    const title = (n.title || "").trim();
    const uuid = n.uuid;
    const type = (n.type || "").toLowerCase();

    if (!title || !uuid) continue;

    // 1. Index the full title
    addToIndex(title, uuid);

    // 2. Short-form from "F19 — Some description" → "F19"
    const dashMatch = title.match(/^([A-Za-z]+\d+)\s*[—–\-:]/);
    if (dashMatch) {
      addToIndex(dashMatch[1], uuid);
    }

    // 3. Raw title if it looks like a short ID (e.g. "F19", "IS1", "R13")
    if (/^[A-Za-z]+\d+$/.test(title)) {
      addToIndex(title, uuid);
    }

    // 4. All embedded short IDs in the title
    const idMatches = title.match(/\b([A-Za-z]{1,4}\d{1,3})\b/g);
    if (idMatches) {
      for (const id of idMatches) {
        addToIndex(id, uuid);
      }
    }

    // 5. Natural language forms: "Fact 19", "Rule 13", "Issue 1", etc.
    //    Extract the numeric part from the short ID, then create
    //    "<TypeName> <number>" entries.
    //    e.g. title="F92" type="fact" → index "fact 92"
    //    e.g. title="IS1" type="issue" → index "issue 1"
    const shortIdMatch = title.match(/^([A-Za-z]+)(\d+)$/);
    if (shortIdMatch && type) {
      const numPart = shortIdMatch[2];
      const prefix = shortIdMatch[1];  // e.g. "F", "IS", "R"
      const nameVariants = TYPE_NAME_VARIANTS[type] || [];
      for (const name of nameVariants) {
        addToIndex(`${name} ${numPart}`, uuid);  // "fact 92", "issue 1"
        // Also index "Fact F92" pattern (type name + full short ID)
        addToIndex(`${name} ${prefix}${numPart}`, uuid);  // "fact f92", "issue is1"
      }
    }
    // Also handle titles like "F19 — description"
    if (dashMatch && type) {
      const numMatch = dashMatch[1].match(/\d+$/);
      const prefixMatch = dashMatch[1].match(/^([A-Za-z]+)/);
      if (numMatch) {
        const numPart = numMatch[0];
        const prefix = prefixMatch ? prefixMatch[1] : "";
        const nameVariants = TYPE_NAME_VARIANTS[type] || [];
        for (const name of nameVariants) {
          addToIndex(`${name} ${numPart}`, uuid);
          if (prefix) {
            addToIndex(`${name} ${prefix}${numPart}`, uuid);
          }
        }
      }
    }

    // 6. For LawNode types, index "Article X" patterns
    if (type === "article" || type === "section" || type === "chapter") {
      const artMatch = title.match(/(Article|Section|Chapter)\s+\d+/i);
      if (artMatch) {
        addToIndex(artMatch[0], uuid);
      }
    }
  }

  console.log(`[Attribution] Built index with ${Object.keys(nodeIndex).length} keys from ${nodes.length} nodes`);
  // Log a sample of keys for debugging
  const sampleKeys = Object.keys(nodeIndex).slice(0, 20);
  console.log(`[Attribution] Sample keys:`, sampleKeys);
}

/**
 * Scan rendered HTML text and wrap node references with attribution spans.
 * Returns the modified HTML string.
 */
function wrapAttributions(html) {
  if (!nodeIndex || Object.keys(nodeIndex).length === 0) return html;

  // Build sorted keys (longest first to avoid partial matches)
  const keys = Object.keys(nodeIndex).sort((a, b) => b.length - a.length);

  // We only process text nodes (not inside HTML tags)
  // Use a temporary DOM element to parse
  const tempDiv = document.createElement("div");
  tempDiv.innerHTML = html;

  _walkTextNodes(tempDiv, keys);

  return tempDiv.innerHTML;
}

/**
 * Recursively walk DOM text nodes and wrap matches with attribution spans.
 */
function _walkTextNodes(element, keys) {
  const childNodes = Array.from(element.childNodes);

  for (const child of childNodes) {
    if (child.nodeType === Node.TEXT_NODE) {
      const text = child.textContent;
      if (!text || text.trim().length === 0) continue;

      const fragment = _replaceTextWithSpans(text, keys);
      if (fragment) {
        child.replaceWith(fragment);
      }
    } else if (child.nodeType === Node.ELEMENT_NODE) {
      // Don't recurse into existing attribution spans or code blocks
      if (child.classList && child.classList.contains("attr-ref")) continue;
      if (child.tagName === "CODE" || child.tagName === "PRE") continue;
      _walkTextNodes(child, keys);
    }
  }
}

/**
 * Given a text string, find all node title matches and return a DocumentFragment
 * with matched portions wrapped in <span class="attr-ref"> elements.
 * Returns null if no matches found.
 *
 * NOTE: We no longer attach event listeners here — they are lost when
 * the fragment is serialized to innerHTML. Instead, we use event delegation
 * on the parent container (see setupAttributionDelegation).
 */
function _replaceTextWithSpans(text, keys) {
  // Build a combined regex for all keys
  // Escape special regex chars in keys, match as whole words where possible
  const patterns = keys.map((k) => {
    const escaped = k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return `\\b${escaped}\\b`;
  });

  if (patterns.length === 0) return null;

  // Combine into one regex (case-insensitive)
  const combinedRegex = new RegExp(`(${patterns.join("|")})`, "gi");

  const matches = text.match(combinedRegex);
  if (!matches || matches.length === 0) return null;

  // Split and rebuild with spans
  const fragment = document.createDocumentFragment();
  let lastIndex = 0;
  let hasMatch = false;

  // Use matchAll for positions
  for (const m of text.matchAll(combinedRegex)) {
    const matchText = m[0];
    const matchIndex = m.index;
    const matchKey = matchText.toLowerCase();

    // Find the UUIDs for this match
    const uuids = nodeIndex[matchKey];
    if (!uuids || uuids.length === 0) continue;

    hasMatch = true;

    // Add text before match
    if (matchIndex > lastIndex) {
      fragment.appendChild(document.createTextNode(text.slice(lastIndex, matchIndex)));
    }

    // Create attribution span (event listeners added via delegation)
    const span = document.createElement("span");
    span.className = "attr-ref";
    span.textContent = matchText;
    span.dataset.uuids = uuids.join(",");

    // Determine the node type for coloring
    const firstUuid = uuids[0];
    const node = rawNodes.find((n) => n.uuid === firstUuid);
    if (node) {
      span.dataset.nodeType = node.type;
      span.classList.add(`attr-ref-${node.type}`);
    }

    fragment.appendChild(span);
    lastIndex = matchIndex + matchText.length;
  }

  if (!hasMatch) return null;

  // Add remaining text
  if (lastIndex < text.length) {
    fragment.appendChild(document.createTextNode(text.slice(lastIndex)));
  }

  return fragment;
}

/**
 * Set up event delegation on the LLM response container.
 * This handles hover (highlight graph nodes) and click (focus graph node)
 * for all .attr-ref spans, even after innerHTML replacement.
 */
function setupAttributionDelegation(container) {
  // Remove old listeners by cloning (in case of re-runs)
  // We use a flag to avoid double-binding
  if (container._attrDelegated) return;
  container._attrDelegated = true;

  container.addEventListener("mouseenter", (e) => {
    const span = e.target.closest(".attr-ref");
    if (!span) return;
    const uuids = (span.dataset.uuids || "").split(",").filter(Boolean);
    // Only highlight nodes that are actually in the graph
    if (uuids.length > 0) highlightGraphNodes(uuids);
  }, true);  // useCapture for mouseenter delegation

  container.addEventListener("mouseleave", (e) => {
    const span = e.target.closest(".attr-ref");
    if (!span) return;
    resetGraphHighlight();
  }, true);

  container.addEventListener("click", (e) => {
    const span = e.target.closest(".attr-ref");
    if (!span) return;
    const uuids = (span.dataset.uuids || "").split(",").filter(Boolean);
    if (uuids.length === 0) return;

    if (network && uuids.length > 0) {
      network.selectNodes(uuids);
      network.focus(uuids[0], { scale: 1.2, animation: true });
      showNodeDetail(uuids[0]);
    }
  });
}

/**
 * Highlight specific nodes in the graph (on hover from LLM response).
 * Dims all other nodes and edges.
 */
function highlightGraphNodes(uuids) {
  if (!network || !nodesDataset || !edgesDataset) return;

  const uuidSet = new Set(uuids);

  // Update node appearances
  const updates = [];
  nodesDataset.forEach((node) => {
    if (uuidSet.has(node.id)) {
      updates.push({
        id: node.id,
        borderWidth: 4,
        shadow: { enabled: true, color: "rgba(108, 92, 231, 0.6)", size: 20 },
        opacity: 1.0,
      });
    } else {
      updates.push({
        id: node.id,
        opacity: 0.15,
      });
    }
  });
  nodesDataset.update(updates);

  // Dim edges not connected to highlighted nodes
  const edgeUpdates = [];
  edgesDataset.forEach((edge) => {
    if (uuidSet.has(edge.from) || uuidSet.has(edge.to)) {
      edgeUpdates.push({ id: edge.id, opacity: 1.0, width: 2.5 });
    } else {
      edgeUpdates.push({ id: edge.id, opacity: 0.08 });
    }
  });
  edgesDataset.update(edgeUpdates);
}

/**
 * Reset graph highlighting back to normal.
 */
function resetGraphHighlight() {
  if (!network || !nodesDataset || !edgesDataset) return;

  const nodeResets = [];
  nodesDataset.forEach((node) => {
    nodeResets.push({
      id: node.id,
      borderWidth: 2,
      shadow: { enabled: false },
      opacity: 1.0,
    });
  });
  nodesDataset.update(nodeResets);

  const edgeResets = [];
  edgesDataset.forEach((edge) => {
    edgeResets.push({ id: edge.id, opacity: 1.0, width: 1.5 });
  });
  edgesDataset.update(edgeResets);
}

// ============================================================
// Strategy Skeleton Definitions
// ============================================================

const STRATEGY_SKELETONS = {
  find_best_path: {
    name: "Find Best Path",
    description: "Fact→Conclusion pathfinding: vector search for Facts (START) and Conclusions (END), then find the shortest IRAC-only paths between them through the graph. Scores paths by length, IRAC type coverage, and key-type bonuses.",
    topPathsName: "Top Paths",
    topPathsLabel: "Controls how many top-scoring output paths are selected after scoring (default 1).",
    steps: [
      {
        title: "Vector Search (Facts + Conclusions ONLY)",
        detail: `START: <span class="skel-pill skel-pill-fact">Fact ×5</span> &nbsp;|&nbsp; END: <span class="skel-pill skel-pill-conclusion">Conclusion ×5</span>`,
      },
      {
        title: "Pathfind: Fact → ... → Conclusion",
        detail: `Find shortest paths from each <span class="skel-pill skel-pill-fact">Fact</span> to each <span class="skel-pill skel-pill-conclusion">Conclusion</span> using IRAC-only edges: <span class="skel-pill skel-pill-rel">RAISES_FACT</span> <span class="skel-pill skel-pill-rel">RAISES_RULE</span> <span class="skel-pill skel-pill-rel">INTERPRETS</span> <span class="skel-pill skel-pill-rel">APPLIES_RULE</span> <span class="skel-pill skel-pill-rel">USES_FACT</span> <span class="skel-pill skel-pill-rel">BASED_ON</span> <span class="skel-pill skel-pill-rel">REFERENCES</span> (excludes HAS_NODE, HAS_CHILD)`,
      },
      {
        title: "Score & Select Top Paths",
        detail: `Score by: length (prefer 2–5 hops), IRAC type coverage (6 types), key-type bonuses (<span class="skel-pill skel-pill-issue">Issue</span> +0.15, <span class="skel-pill skel-pill-application">App</span> +0.15, <span class="skel-pill skel-pill-interpretation">Interp</span> +0.10, <span class="skel-pill skel-pill-conclusion">Conc</span> +0.10) → select <strong>Top Paths</strong> best`,
      },
      {
        title: "IRAC Pattern Expansion",
        detail: `From path nodes, expand via 9 schema patterns: <span class="skel-pill skel-pill-issue">Issue</span>→<span class="skel-pill skel-pill-fact">Fact</span>, <span class="skel-pill skel-pill-issue">Issue</span>→<span class="skel-pill skel-pill-rule">Rule</span>, <span class="skel-pill skel-pill-rule">Rule</span>←<span class="skel-pill skel-pill-interpretation">Interp</span>, <span class="skel-pill skel-pill-rule">Rule</span>←<span class="skel-pill skel-pill-application">App</span>, <span class="skel-pill skel-pill-application">App</span>←<span class="skel-pill skel-pill-conclusion">Conc</span>, etc.`,
      },
      {
        title: "Format Context → LLM",
        detail: `Path nodes + expanded neighbors formatted with path details for the LLM`,
      },
    ],
  },

  issue_hub: {
    name: "Issue Hub",
    description: "Issue-centric: find the most relevant Issue nodes via vector search, then expand all connected IRAC nodes outward from each hub — Facts, Rules, Interpretations, Applications, Conclusions, and referenced LawNodes.",
    topPathsName: "Issue Hubs",
    topPathsLabel: "Controls how many Issue starting nodes are retrieved from vector search (default 1).",
    steps: [
      {
        title: "Vector Search (Issues table ONLY)",
        detail: `Search <span class="skel-pill skel-pill-issue">Issue</span> table for top-k most relevant issue nodes → deduplicate by UUID`,
      },
      {
        title: "Expand Each Issue Hub",
        detail: `For each <span class="skel-pill skel-pill-issue">Issue</span> hub, traverse all connected IRAC edges:`,
      },
      {
        title: "&nbsp;&nbsp;→ RAISES_FACT → Facts",
        detail: `<span class="skel-pill skel-pill-issue">Issue</span> <span class="skel-pill skel-pill-rel">RAISES_FACT</span> → <span class="skel-pill skel-pill-fact">All connected Facts</span>`,
      },
      {
        title: "&nbsp;&nbsp;→ RAISES_RULE → Rules",
        detail: `<span class="skel-pill skel-pill-issue">Issue</span> <span class="skel-pill skel-pill-rel">RAISES_RULE</span> → <span class="skel-pill skel-pill-rule">All connected Rules</span>`,
      },
      {
        title: "&nbsp;&nbsp;→ Rules ← INTERPRETS ← Interpretations",
        detail: `For each <span class="skel-pill skel-pill-rule">Rule</span>, find <span class="skel-pill skel-pill-interpretation">Interpretations</span> via <span class="skel-pill skel-pill-rel">INTERPRETS</span>`,
      },
      {
        title: "&nbsp;&nbsp;→ Rules ← APPLIES_RULE ← Applications",
        detail: `For each <span class="skel-pill skel-pill-rule">Rule</span>, find <span class="skel-pill skel-pill-application">Applications</span> via <span class="skel-pill skel-pill-rel">APPLIES_RULE</span>`,
      },
      {
        title: "&nbsp;&nbsp;→ Applications ← BASED_ON ← Conclusions",
        detail: `For each <span class="skel-pill skel-pill-application">Application</span>, find <span class="skel-pill skel-pill-conclusion">Conclusions</span> via <span class="skel-pill skel-pill-rel">BASED_ON</span>`,
      },
      {
        title: "&nbsp;&nbsp;→ Rules → REFERENCES → LawNodes",
        detail: `For each <span class="skel-pill skel-pill-rule">Rule</span>, find <span class="skel-pill skel-pill-law">LawNodes</span> via <span class="skel-pill skel-pill-rel">REFERENCES</span>`,
      },
      {
        title: "Format Context → LLM",
        detail: `All hub nodes assembled as Issue-centric IRAC context for the LLM`,
      },
    ],
  },

  reasoning_chain: {
    name: "Reasoning Chain",
    description: "Application-centric: vector search ONLY on Applications as chain seeds (the IRAC hub — most connected node type with 3 direct edge types). Walk graph edges outward to discover the full IRAC context within 2 hops.",
    topPathsName: "App Seeds",
    topPathsLabel: "Controls how many Application starting nodes are retrieved from vector search (default 1).",
    steps: [
      {
        title: "Vector Search (Applications ONLY)",
        detail: `Search <span class="skel-pill skel-pill-application">Application ×k</span> table only — these are the chain seeds (IRAC hub with 3 direct edge types)`,
      },
      {
        title: "Walk: Application → Rule + Fact + Conclusion",
        detail: `<span class="skel-pill skel-pill-application">App</span> <span class="skel-pill skel-pill-rel">APPLIES_RULE</span> → <span class="skel-pill skel-pill-rule">Rule</span> &nbsp;|&nbsp; <span class="skel-pill skel-pill-application">App</span> <span class="skel-pill skel-pill-rel">USES_FACT</span> → <span class="skel-pill skel-pill-fact">Fact</span> &nbsp;|&nbsp; <span class="skel-pill skel-pill-conclusion">Conc</span> <span class="skel-pill skel-pill-rel">BASED_ON</span> → <span class="skel-pill skel-pill-application">App</span>`,
      },
      {
        title: "Walk: Rule ← Issue → Facts",
        detail: `<span class="skel-pill skel-pill-rule">Rule</span> ← <span class="skel-pill skel-pill-rel">RAISES_RULE</span> ← <span class="skel-pill skel-pill-issue">Issue</span> → <span class="skel-pill skel-pill-rel">RAISES_FACT</span> → <span class="skel-pill skel-pill-fact">Additional Facts</span>`,
      },
      {
        title: "Walk: Rule ← Interpretation",
        detail: `<span class="skel-pill skel-pill-interpretation">Interp</span> <span class="skel-pill skel-pill-rel">INTERPRETS</span> → <span class="skel-pill skel-pill-rule">Rule</span>`,
      },
      {
        title: "Assemble Full Chain (IRAC order)",
        detail: `<span class="skel-pill skel-pill-fact">Fact</span> → <span class="skel-pill skel-pill-issue">Issue</span> → <span class="skel-pill skel-pill-rule">Rule</span> → <span class="skel-pill skel-pill-interpretation">Interp</span> + <span class="skel-pill skel-pill-application">App</span> → <span class="skel-pill skel-pill-conclusion">Conc</span> (all 6 types within 2 hops)`,
      },
      {
        title: "Format Context → LLM",
        detail: `All chain nodes assembled as complete IRAC context for the LLM (no additional vector searches needed)`,
      },
    ],
  },

  find_similar_cases: {
    name: "Find Similar Cases",
    description: "Case-master frequency ranking + LawNode bridge: vector search for seeds, rank case_masters by how many seeds belong to them, selectively expand the relevant IRAC subgraph, then bridge to target cases via shared LawNodes.",
    topPathsName: "Source Cases",
    topPathsLabel: "Controls how many source case_masters are selected as starting points (default 1). More = more source cases compared.",
    steps: [
      {
        title: "Vector Search (Rules ×5, Issues ×5, Facts ×3, Interps ×3)",
        detail: `Search <span class="skel-pill skel-pill-rule">Rule ×5</span> <span class="skel-pill skel-pill-issue">Issue ×5</span> <span class="skel-pill skel-pill-fact">Fact ×3</span> <span class="skel-pill skel-pill-interpretation">Interp ×3</span> → deduplicate seed nodes`,
      },
      {
        title: "Find case_master for each seed",
        detail: `For each seed node, find its <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">case_master</span> via <span class="skel-pill skel-pill-rel">HAS_NODE</span>`,
      },
      {
        title: "Rank case_masters → pick SOURCE cases",
        detail: `Rank <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">case_masters</span> by seed frequency → select <strong>Source Cases</strong> most relevant source case(s)`,
      },
      {
        title: "Selectively expand source IRAC context",
        detail: `From seeds in each source case: <span class="skel-pill skel-pill-issue">Issue</span> → <span class="skel-pill skel-pill-fact">Facts</span> + <span class="skel-pill skel-pill-rule">Rules</span> → <span class="skel-pill skel-pill-interpretation">Interps</span> + <span class="skel-pill skel-pill-application">Apps</span> → <span class="skel-pill skel-pill-conclusion">Conc</span> (only seed-connected nodes, not entire case)`,
      },
      {
        title: "Find LawNodes from source Rules",
        detail: `Source <span class="skel-pill skel-pill-rule">Rules</span> → <span class="skel-pill skel-pill-rel">REFERENCES</span> → <span class="skel-pill skel-pill-law">LawNodes</span>`,
      },
      {
        title: "Bridge: find TARGET cases via shared LawNodes",
        detail: `For each <span class="skel-pill skel-pill-law">LawNode</span>, find <strong>other cases'</strong> <span class="skel-pill skel-pill-rule">Rules</span> that also <span class="skel-pill skel-pill-rel">REFERENCE</span> it → identify their <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">case_masters</span> as TARGET cases`,
      },
      {
        title: "Selectively expand target IRAC context",
        detail: `For each target case, expand only the bridging <span class="skel-pill skel-pill-rule">Rules</span> → <span class="skel-pill skel-pill-issue">Issues</span> + <span class="skel-pill skel-pill-fact">Facts (≤5)</span> + <span class="skel-pill skel-pill-interpretation">Interps</span> + <span class="skel-pill skel-pill-application">Apps</span> → <span class="skel-pill skel-pill-conclusion">Conc</span>`,
      },
      {
        title: "Format Cross-Case Context → LLM",
        detail: `Source case IRAC + shared <span class="skel-pill skel-pill-law">LawNodes</span> + target case IRAC formatted for cross-case comparison`,
      },
    ],
  },

  find_from_law: {
    name: "Find From Law",
    description: "LawNode-centric case discovery: 3-phase search (Neo4j text + vector + LLM reranking) for matching legal provisions (Articles, Sections, etc.), then find all cases that cite those laws via REFERENCES relationships, and expand their IRAC context to show how each case interprets and applies the law.",
    topPathsName: "Law Entries",
    topPathsLabel: "Controls how many LawNode starting nodes are used as entry points (default 1). All cases citing those laws are returned.",
    steps: [
      {
        title: "Find Target LawNode(s)",
        detail: `Neo4j text search + vector search + LLM reranking → select top-k <span class="skel-pill skel-pill-law">LawNode</span> targets (Articles, Sections, etc.)`,
      },
      {
        title: "Find Rules that REFERENCE these LawNodes",
        detail: `For each <span class="skel-pill skel-pill-law">LawNode</span>, find all <span class="skel-pill skel-pill-rule">Rules</span> connected via <span class="skel-pill skel-pill-rel">REFERENCES</span>`,
      },
      {
        title: "Group Rules by case_master",
        detail: `For each <span class="skel-pill skel-pill-rule">Rule</span>, find its <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">case_master</span> via <span class="skel-pill skel-pill-rel">HAS_NODE</span> → rank cases by number of citing rules`,
      },
      {
        title: "Expand IRAC context per case",
        detail: `For each case's bridging <span class="skel-pill skel-pill-rule">Rules</span>: <span class="skel-pill skel-pill-rule">Rule</span> ← <span class="skel-pill skel-pill-issue">Issues</span> → <span class="skel-pill skel-pill-fact">Facts</span> + <span class="skel-pill skel-pill-interpretation">Interps</span> + <span class="skel-pill skel-pill-application">Apps</span> → <span class="skel-pill skel-pill-conclusion">Conc</span>`,
      },
      {
        title: "Build Law → Case paths",
        detail: `<span class="skel-pill skel-pill-law">LawNode</span> → [citing <span class="skel-pill skel-pill-rule">Rules</span>] → <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">Case</span> (with full IRAC context)`,
      },
      {
        title: "Format Context → LLM",
        detail: `LawNode + all citing cases' IRAC context formatted for the LLM to analyze how each case interprets the law`,
      },
    ],
  },

  law_tree_explorer: {
    name: "Law Tree Explorer",
    description: "Hierarchical LawNode traversal: find a target legal provision via 3-phase search (Neo4j text + vector + LLM reranking), walk UP the HAS_CHILD hierarchy (to parent Chapter/Act), find SIBLINGS (same-parent cousins), and walk DOWN (to child Paragraphs/Explanations), then for each node in the tree show which case Issues cite it. Clean output — only Issues shown, no intermediate IRAC nodes.",
    topPathsName: "Tree Roots",
    topPathsLabel: "Controls how many target LawNode starting nodes are used as tree roots (default 1).",
    steps: [
      {
        title: "Find Target LawNode(s)",
        detail: `Neo4j text search + vector search + LLM reranking → select top-k <span class="skel-pill skel-pill-law">LawNode</span> targets (Articles, Sections, etc.)`,
      },
      {
        title: "Walk UP: HAS_CHILD hierarchy (ancestors)",
        detail: `From each target <span class="skel-pill skel-pill-law">LawNode</span>, traverse <span class="skel-pill skel-pill-rel">HAS_CHILD</span> in reverse to find parent <span class="skel-pill skel-pill-law">Chapter</span> → <span class="skel-pill skel-pill-law">Act</span> (up to 2 levels)`,
      },
      {
        title: "Find SIBLINGS (same-parent cousins)",
        detail: `From each target <span class="skel-pill skel-pill-law">LawNode</span>, find the parent, then get all other children of that parent — these are sibling <span class="skel-pill skel-pill-law">Articles</span> / <span class="skel-pill skel-pill-law">Sections</span> at the same level`,
      },
      {
        title: "Walk DOWN: HAS_CHILD hierarchy (descendants)",
        detail: `From each target <span class="skel-pill skel-pill-law">LawNode</span>, traverse <span class="skel-pill skel-pill-rel">HAS_CHILD</span> forward to find child <span class="skel-pill skel-pill-law">Paragraphs</span>, <span class="skel-pill skel-pill-law">Explanations</span>, <span class="skel-pill skel-pill-law">Exceptions</span> (up to 2 levels)`,
      },
      {
        title: "Find Rules → Issues per LawNode",
        detail: `For each <span class="skel-pill skel-pill-law">LawNode</span> in tree: find <span class="skel-pill skel-pill-rule">Rules</span> via <span class="skel-pill skel-pill-rel">REFERENCES</span> → find <span class="skel-pill skel-pill-issue">Issues</span> via <span class="skel-pill skel-pill-rel">RAISES_RULE</span> (clean: only Issues shown)`,
      },
      {
        title: "Annotate tree with case citations",
        detail: `Each <span class="skel-pill skel-pill-law">LawNode</span> annotated with citing <span class="skel-pill skel-pill-issue">Issues</span> and their <span class="skel-pill skel-pill-case_master" style="background:#636e72;color:#fff">case_master</span> names`,
      },
      {
        title: "Format Tree Context → LLM",
        detail: `Full law hierarchy tree + per-node case Issue annotations formatted for the LLM to analyze which parts of the law are most cited`,
      },
    ],
  },
};

// ============================================================
// Strategy → Example Query mapping (Grindr GDPR case)
// Shown as grayed-out placeholder text in the query textarea
// ============================================================
const STRATEGY_EXAMPLE_QUERIES = {
  find_best_path:
    "What were the key facts in the Grindr case and what conclusions did the DPA reach about consent validity?",
  issue_hub:
    "What legal issues were raised in the Grindr GDPR case regarding consent for sharing personal data with ad partners?",
  reasoning_chain:
    "How did the Norwegian DPA apply GDPR rules on valid consent in the Grindr case?",
  find_similar_cases:
    "Which GDPR cases involve similar consent violations as the Grindr case?",
  find_from_law:
    "Which cases reference GDPR Article 6 on lawfulness of processing?",
  law_tree_explorer:
    "What is the structure of GDPR Article 9 on special categories of data and which cases cite it?",
};

/**
 * Update the query textarea placeholder based on the selected strategy.
 */
function updateQueryPlaceholder(strategyValue) {
  const textarea = document.getElementById("queryInput");
  const example = STRATEGY_EXAMPLE_QUERIES[strategyValue];
  if (textarea && example) {
    textarea.placeholder = `e.g. ${example}`;
  }
}

/**
 * Update the "Top Paths" input label to match the selected strategy's
 * parameter name (e.g. "Issue Hubs", "App Seeds", "Source Cases", etc.)
 */
function updateTopPathsLabel(strategyValue) {
  const skeleton = STRATEGY_SKELETONS[strategyValue];
  const label = document.querySelector('label[for="topkInput"]');
  if (label && skeleton && skeleton.topPathsName) {
    label.textContent = skeleton.topPathsName;
  } else if (label) {
    label.textContent = "Top Paths";
  }
}

function renderSkeleton(strategyValue) {
  const container = document.getElementById("skeletonContent");
  const badge = document.getElementById("skeletonStrategyName");
  const skeleton = STRATEGY_SKELETONS[strategyValue];

  if (!skeleton) {
    container.innerHTML = '<p class="skeleton-placeholder">Unknown strategy</p>';
    badge.textContent = "—";
    return;
  }

  badge.textContent = skeleton.name;

  let html = `<p class="skeleton-desc">${skeleton.description}</p>`;
  html += '<div class="skeleton-flow">';

  skeleton.steps.forEach((step, i) => {
    if (i > 0) {
      html += '<div class="skeleton-arrow">↓</div>';
    }
    html += `
      <div class="skeleton-step">
        <div class="step-num">${i + 1}</div>
        <div class="step-body">
          <div class="step-title">${step.title}</div>
          <div class="step-detail">${step.detail}</div>
        </div>
      </div>`;
  });

  html += '</div>';
  html += `<div class="skel-note">⚙️ <strong>${skeleton.topPathsName || "Top Paths"}</strong>: ${skeleton.topPathsLabel}</div>`;

  container.innerHTML = html;
}

// ============================================================
// Exact Paths Rendering
// ============================================================

/**
 * Render the exact reasoning paths derived by the strategy.
 * Each path object has:
 *   - path_string: aggregated summary like "IS1 (issue) → [14 facts] → ..."
 *   - path_details: array of edge dicts { from_node, from_type, relationship, to_node, to_type }
 *
 * Clicking a path card expands it to show a mini vis-network graph of the
 * actual nodes and edges in that path.
 */
function renderExactPaths(paths) {
  const container = document.getElementById("pathsContent");
  const badge = document.getElementById("pathsCount");

  if (!paths || paths.length === 0) {
    container.innerHTML = '<p class="paths-placeholder">No reasoning paths found for this query</p>';
    badge.textContent = "0 paths";
    return;
  }

  badge.textContent = `${paths.length} path${paths.length > 1 ? "s" : ""}`;

  // Map keywords in segments to IRAC types for coloring
  function segmentType(seg) {
    const s = seg.toLowerCase();
    if (s.includes("issue"))          return "issue";
    if (s.includes("fact"))           return "fact";
    if (s.includes("rule"))           return "rule";
    if (s.includes("interpretation")) return "interpretation";
    if (s.includes("application"))    return "application";
    if (s.includes("conclusion"))     return "conclusion";
    if (s.includes("law"))            return "law";
    return "default";
  }

  let html = `<div class="paths-summary">${paths.length} reasoning path${paths.length > 1 ? "s" : ""} derived by the strategy</div>`;

  paths.forEach((pathObj, idx) => {
    // Support both old string format and new object format
    const pathStr = typeof pathObj === "string" ? pathObj : (pathObj.path_string || "");
    const pathDetails = typeof pathObj === "object" ? (pathObj.path_details || []) : [];
    const hasDetails = pathDetails.length > 0;

    // Strip the leading "Path N:" prefix if present
    let display = pathStr;
    const prefixMatch = display.match(/^Path\s+\d+:\s*/i);
    let pathLabel = `Path ${idx + 1}`;
    if (prefixMatch) {
      pathLabel = prefixMatch[0].replace(/:\s*$/, "").trim();
      display = display.slice(prefixMatch[0].length);
    }

    // Split by → or ← to get segments
    const segments = display.split(/\s*[→←]\s*/);

    html += `<div class="path-card${hasDetails ? " path-card-expandable" : ""}" data-path-idx="${idx}">`;
    html += `<div class="path-header">${pathLabel}<span class="path-length">${segments.length} steps</span>`;
    if (hasDetails) {
      html += `<span class="path-expand-hint">▶ click to expand graph</span>`;
    }
    html += `</div>`;
    html += `<div class="path-chain">`;

    segments.forEach((seg, segIdx) => {
      const type = segmentType(seg);
      const typeClass = `path-seg-${type}`;
      html += `<div class="path-seg ${typeClass}">`;
      html += `<span class="path-seg-text">${seg.trim()}</span>`;
      html += `</div>`;

      // Arrow between segments
      if (segIdx < segments.length - 1) {
        html += `<div class="path-arrow"><span class="path-arrow-line">→</span></div>`;
      }
    });

    html += `</div>`;

    // Placeholder for the expanded mini graph
    if (hasDetails) {
      html += `<div class="path-graph-wrapper" id="pathGraph-${idx}" style="display:none">`;
      html += `<div class="path-graph-container" id="pathGraphContainer-${idx}"></div>`;
      html += `</div>`;
    }

    html += `</div>`;
  });

  container.innerHTML = html;

  // Attach click handlers for expandable path cards
  container.querySelectorAll(".path-card-expandable").forEach((card) => {
    card.addEventListener("click", (e) => {
      // Don't toggle if clicking inside the graph itself
      if (e.target.closest(".path-graph-wrapper")) return;

      const idx = parseInt(card.dataset.pathIdx);
      const wrapper = document.getElementById(`pathGraph-${idx}`);
      const hint = card.querySelector(".path-expand-hint");

      if (wrapper.style.display === "none") {
        wrapper.style.display = "block";
        card.classList.add("path-card-expanded");
        if (hint) hint.textContent = "▼ click to collapse";
        // Build the mini graph (only once)
        if (!wrapper.dataset.rendered) {
          const pathObj = paths[idx];
          const details = typeof pathObj === "object" ? (pathObj.path_details || []) : [];
          _renderPathMiniGraph(`pathGraphContainer-${idx}`, details);
          wrapper.dataset.rendered = "1";
        }
      } else {
        wrapper.style.display = "none";
        card.classList.remove("path-card-expanded");
        if (hint) hint.textContent = "▶ click to expand graph";
      }
    });
  });
}

/**
 * Build a mini vis-network graph inside the given container element,
 * showing the actual nodes and edges from path_details.
 * Uses the same default force-directed layout as the main Knowledge Graph.
 *
 * path_details: [ { from_node, from_type, relationship, to_node, to_type }, ... ]
 */
function _renderPathMiniGraph(containerId, pathDetails) {
  const container = document.getElementById(containerId);
  if (!container || !pathDetails || pathDetails.length === 0) return;

  // For find_similar_cases, build a simplified bridge-only graph:
  // Case A → shared LawNodes → Case B (matching the displayed path_string)
  const LAW_TYPES = new Set(["Act", "Chapter", "Section", "Article",
    "Directive", "Case Law", "National Law", "Guidance", "Other"]);

  if (lastStrategyUsed === "find_similar_cases") {
    _renderBridgeMiniGraph(container, pathDetails, LAW_TYPES);
    return;
  }

  // Build unique nodes from path_details
  // Use UUIDs when available (from_uuid/to_uuid) to avoid cross-case
  // title collisions (e.g. both cases have "R1", "F1", etc.)
  const uuidToRawNode = {};
  const titleToRawNode = {};
  for (const n of rawNodes) {
    if (n.uuid) uuidToRawNode[n.uuid] = n;
    const t = (n.title || "").toLowerCase();
    if (t && !titleToRawNode[t]) titleToRawNode[t] = n;
  }

  const nodeMap = {};  // key → { id, label, type }
  function ensureNode(title, type, uuid) {
    // Prefer UUID-based lookup to avoid cross-case title collisions
    if (uuid && uuidToRawNode[uuid]) {
      const raw = uuidToRawNode[uuid];
      if (!nodeMap[uuid]) {
        nodeMap[uuid] = { id: raw.uuid, label: title || raw.title, type: raw.type || type };
      }
      return nodeMap[uuid].id;
    }

    // Fallback to title-based lookup (legacy path_details without UUIDs)
    const key = title.toLowerCase();
    if (nodeMap[key]) return nodeMap[key].id;

    const raw = titleToRawNode[key];
    const id = raw ? raw.uuid : `_mini_${Object.keys(nodeMap).length}`;
    const nodeType = raw ? raw.type : type;

    nodeMap[key] = { id, label: title, type: nodeType };
    return id;
  }

  const edgeList = [];
  const edgeSet = new Set();

  for (const d of pathDetails) {
    const fromId = ensureNode(d.from_node, d.from_type, d.from_uuid);
    const toId = ensureNode(d.to_node, d.to_type, d.to_uuid);
    // Deduplicate by source→target pair only (1 edge per node pair)
    const edgeKey = `${fromId}|${toId}`;
    if (!edgeSet.has(edgeKey)) {
      edgeSet.add(edgeKey);
      edgeList.push({ from: fromId, to: toId, rel: d.relationship || "RELATED" });
    }
  }

  // Build vis datasets (same style as main graph)
  const visNodes = Object.values(nodeMap).map((n) => {
    const col = NODE_COLORS[n.type] || DEFAULT_COLOR;
    const shape = NODE_SHAPES[n.type] || "dot";
    const displayLabel = n.label.length > 40 ? n.label.slice(0, 37) + "…" : n.label;
    return {
      id: n.id,
      label: displayLabel,
      title: `[${n.type}] ${n.label}`,
      shape: shape,
      size: shape === "dot" ? 18 : 16,
      color: { background: col.bg, border: col.border, highlight: { background: col.bg, border: "#fff" } },
      font: { color: col.font, size: 12, face: "Inter, sans-serif", multi: true },
      borderWidth: 2,
    };
  });

  const visEdges = edgeList.map((e, i) => {
    const rel = e.rel || "RELATED";
    const isContext = rel === "CONTEXT_OF";
    const isHasNode = rel === "HAS_NODE";
    const isHasChild = rel === "HAS_CHILD";
    const isStructural = isContext || isHasNode || isHasChild;
    return {
      id: `me${i}`,
      from: e.from,
      to: e.to,
      label: isContext ? "context" : isHasNode ? "belongs to" : isHasChild ? "has child" : rel.replace(/_/g, " "),
      arrows: "to",
      color: { color: isStructural ? "#95a5a6" : "#444c63", highlight: "#6c5ce7" },
      font: { color: isStructural ? "#999" : "#666", size: 9, strokeWidth: 0 },
      smooth: { type: "dynamic", roundness: 0.1 },
      width: isHasChild ? 2.0 : isStructural ? 1.0 : 1.5,
      dashes: isContext ? [5, 5] : isHasNode ? [8, 4] : isHasChild ? [3, 3] : false,
    };
  });

  const data = {
    nodes: new vis.DataSet(visNodes),
    edges: new vis.DataSet(visEdges),
  };

  // Use the same default force-directed layout as the main Knowledge Graph
  const options = {
    physics: {
      solver: "forceAtlas2Based",
      forceAtlas2Based: {
        gravitationalConstant: -50,
        centralGravity: 0.005,
        springLength: 160,
        springConstant: 0.06,
        damping: 0.4,
      },
      stabilization: { iterations: 200, fit: true },
    },
    interaction: {
      hover: true,
      tooltipDelay: 150,
      zoomView: true,
      dragView: true,
    },
    layout: { improvedLayout: true },
    edges: { selectionWidth: 2 },
  };

  const miniNetwork = new vis.Network(container, data, options);

  // Click a node in the mini graph → show node detail panel (same as main graph)
  miniNetwork.on("click", (params) => {
    if (params.nodes.length > 0) {
      const uuid = params.nodes[0];
      if (uuid && !uuid.startsWith("_mini_")) {
        showNodeDetail(uuid);
      }
    }
  });

  // Show node count
  const countEl = document.createElement("div");
  countEl.className = "path-graph-count";
  countEl.textContent = `${visNodes.length} nodes · ${visEdges.length} edges`;
  container.parentElement.appendChild(countEl);
}

/**
 * Build a simplified bridge-only mini graph for find_similar_cases.
 * Shows: Case A → shared LawNodes → Case B
 * Filters out all IRAC detail nodes, keeping only the cross-case bridge.
 */
function _renderBridgeMiniGraph(container, pathDetails, LAW_TYPES) {
  // Collect LawNode UUIDs and the case_master UUIDs from path_details categories
  const lawNodeUuids = new Set();
  const sourceCaseRuleUuids = new Set();
  const targetCaseRuleUuids = new Set();

  for (const d of pathDetails) {
    if (d.relationship === "REFERENCES") {
      // Rule → LawNode edge
      const lawUuid = d.to_uuid;
      const ruleUuid = d.from_uuid;
      if (lawUuid) lawNodeUuids.add(lawUuid);
      if (ruleUuid) {
        if (d.category === "source_case") sourceCaseRuleUuids.add(ruleUuid);
        else if (d.category === "target_case") targetCaseRuleUuids.add(ruleUuid);
      }
    }
  }

  // Find case_master nodes from rawNodes
  const caseMasters = rawNodes.filter(n => n.type === "case_master");

  // Find which case_masters own the source/target rules via rawEdges
  let sourceMaster = null;
  let targetMaster = null;
  const masterUuids = new Set(caseMasters.map(m => m.uuid));

  for (const e of rawEdges) {
    if (e.relationship !== "HAS_NODE") continue;
    if (!masterUuids.has(e.source)) continue;
    if (sourceCaseRuleUuids.has(e.target) && !sourceMaster) {
      sourceMaster = caseMasters.find(m => m.uuid === e.source);
    }
    if (targetCaseRuleUuids.has(e.target) && !targetMaster) {
      targetMaster = caseMasters.find(m => m.uuid === e.source);
    }
    if (sourceMaster && targetMaster) break;
  }

  // Fallback: if we couldn't find masters via edges, pick from caseMasters list
  if (!sourceMaster && caseMasters.length > 0) sourceMaster = caseMasters[0];
  if (!targetMaster && caseMasters.length > 1) targetMaster = caseMasters[1];
  if (!targetMaster && caseMasters.length > 0 && !sourceMaster) targetMaster = caseMasters[0];

  // Build nodes: case_masters + LawNodes
  const nodeMap = {};
  function addNode(uuid, label, type) {
    if (!uuid || nodeMap[uuid]) return;
    nodeMap[uuid] = { id: uuid, label: label, type: type };
  }

  if (sourceMaster) addNode(sourceMaster.uuid, sourceMaster.title || "Source Case", "case_master");
  if (targetMaster) addNode(targetMaster.uuid, targetMaster.title || "Target Case", "case_master");

  // Add LawNodes from rawNodes
  for (const n of rawNodes) {
    if (lawNodeUuids.has(n.uuid)) {
      addNode(n.uuid, n.title || "LawNode", n.type || "Article");
    }
  }

  // Build edges: source_case → LawNode, LawNode → target_case
  const edgeList = [];
  const edgeSet = new Set();

  for (const lawUuid of lawNodeUuids) {
    if (!nodeMap[lawUuid]) continue;

    if (sourceMaster && nodeMap[sourceMaster.uuid]) {
      const key = `${sourceMaster.uuid}|${lawUuid}`;
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        edgeList.push({ from: sourceMaster.uuid, to: lawUuid, rel: "REFERENCES" });
      }
    }
    if (targetMaster && nodeMap[targetMaster.uuid]) {
      const key = `${lawUuid}|${targetMaster.uuid}`;
      if (!edgeSet.has(key)) {
        edgeSet.add(key);
        edgeList.push({ from: lawUuid, to: targetMaster.uuid, rel: "REFERENCED_BY" });
      }
    }
  }

  // Build vis datasets
  const visNodes = Object.values(nodeMap).map((n) => {
    const col = NODE_COLORS[n.type] || DEFAULT_COLOR;
    const shape = NODE_SHAPES[n.type] || "dot";
    const displayLabel = n.label.length > 40 ? n.label.slice(0, 37) + "…" : n.label;
    const isCaseMaster = n.type === "case_master";
    return {
      id: n.id,
      label: displayLabel,
      title: `[${n.type}] ${n.label}`,
      shape: shape,
      size: isCaseMaster ? 28 : 20,
      color: { background: col.bg, border: col.border, highlight: { background: col.bg, border: "#fff" } },
      font: { color: col.font, size: isCaseMaster ? 14 : 12, face: "Inter, sans-serif", multi: true, bold: isCaseMaster },
      borderWidth: isCaseMaster ? 3 : 2,
    };
  });

  const visEdges = edgeList.map((e, i) => ({
    id: `bridge_e${i}`,
    from: e.from,
    to: e.to,
    label: e.rel === "REFERENCED_BY" ? "REFERENCES" : e.rel.replace(/_/g, " "),
    arrows: "to",
    color: { color: "#e17055", highlight: "#6c5ce7" },
    font: { color: "#e17055", size: 10, strokeWidth: 0 },
    smooth: { type: "dynamic", roundness: 0.2 },
    width: 2,
  }));

  if (visNodes.length === 0) return;

  const data = {
    nodes: new vis.DataSet(visNodes),
    edges: new vis.DataSet(visEdges),
  };

  const options = {
    physics: {
      solver: "forceAtlas2Based",
      forceAtlas2Based: {
        gravitationalConstant: -80,
        centralGravity: 0.01,
        springLength: 200,
        springConstant: 0.04,
        damping: 0.4,
      },
      stabilization: { iterations: 200, fit: true },
    },
    interaction: {
      hover: true,
      tooltipDelay: 150,
      zoomView: true,
      dragView: true,
    },
    layout: { improvedLayout: true },
    edges: { selectionWidth: 2 },
  };

  const miniNetwork = new vis.Network(container, data, options);

  miniNetwork.on("click", (params) => {
    if (params.nodes.length > 0) {
      const uuid = params.nodes[0];
      if (uuid && !uuid.startsWith("_mini_")) {
        showNodeDetail(uuid);
      }
    }
  });

  const countEl = document.createElement("div");
  countEl.className = "path-graph-count";
  countEl.textContent = `${visNodes.length} nodes · ${visEdges.length} edges (bridge only)`;
  container.parentElement.appendChild(countEl);
}

// ============================================================
// Node Type Filtering
// ============================================================

/**
 * Normalize a node type to the filter category used by the filter buttons.
 * LawNode types (Act, Chapter, Section, Article) all map to "law".
 */
function filterCategory(nodeType) {
  if (GDPR_LAW_TYPES.includes(nodeType)) return "law";
  if (NON_GDPR_LAW_TYPES.includes(nodeType)) return "non_gdpr";
  return nodeType || "unknown";
}

/**
 * Apply the current hiddenTypes filter to the graph.
 * Hidden nodes are removed, and their edges are bridged:
 *   If A→B→C and B is hidden, a bridged edge A→C is created.
 */
function applyNodeFilter() {
  if (!rawNodes.length) return;

  // Determine which nodes are visible
  const visibleUuids = new Set();
  const hiddenUuids = new Set();
  for (const n of rawNodes) {
    if (hiddenTypes.has(filterCategory(n.type))) {
      hiddenUuids.add(n.uuid);
    } else {
      visibleUuids.add(n.uuid);
    }
  }

  // Build adjacency from raw edges
  // adj: uuid → [{target, rel}, ...]
  // radj: uuid → [{source, rel}, ...]
  const adj = {};   // forward: source → targets
  const radj = {};  // reverse: target → sources
  for (const e of rawEdges) {
    if (!adj[e.source]) adj[e.source] = [];
    adj[e.source].push({ target: e.target, rel: e.relationship });
    if (!radj[e.target]) radj[e.target] = [];
    radj[e.target].push({ source: e.source, rel: e.relationship });
  }

  // Build bridged edges: for each hidden node, connect its visible predecessors
  // to its visible successors. Use BFS to skip chains of hidden nodes.
  const filteredEdges = [];
  const edgeSet = new Set();

  function addEdge(src, tgt, rel) {
    // Deduplicate by source→target pair only (keep at most 1 edge per node pair)
    const key = `${src}|${tgt}`;
    if (!edgeSet.has(key)) {
      edgeSet.add(key);
      filteredEdges.push({ source: src, target: tgt, relationship: rel });
    }
  }

  // First, add all edges between visible nodes directly
  for (const e of rawEdges) {
    if (visibleUuids.has(e.source) && visibleUuids.has(e.target)) {
      addEdge(e.source, e.target, e.relationship);
    }
  }

  // For each hidden node, find reachable visible successors via hidden chains
  // and connect each visible predecessor to them.
  for (const hUuid of hiddenUuids) {
    // Find all visible predecessors (nodes with edge → hUuid)
    const predecessors = (radj[hUuid] || [])
      .filter(x => visibleUuids.has(x.source))
      .map(x => ({ uuid: x.source, rel: x.rel }));

    // BFS forward from hUuid through hidden nodes to find visible successors
    const visited = new Set([hUuid]);
    const queue = [hUuid];
    const successors = [];  // { uuid, rel }

    while (queue.length > 0) {
      const cur = queue.shift();
      for (const edge of (adj[cur] || [])) {
        if (visited.has(edge.target)) continue;
        visited.add(edge.target);
        if (visibleUuids.has(edge.target)) {
          successors.push({ uuid: edge.target, rel: edge.rel });
        } else if (hiddenUuids.has(edge.target)) {
          queue.push(edge.target);  // continue through hidden chain
        }
      }
    }

    // Bridge: connect each predecessor to each successor
    for (const pred of predecessors) {
      for (const succ of successors) {
        addEdge(pred.uuid, succ.uuid, succ.rel);
      }
    }
  }

  // Filter nodes
  const filteredNodes = rawNodes.filter(n => visibleUuids.has(n.uuid));

  // Re-render graph with filtered data
  renderGraph(filteredNodes, filteredEdges);
}

/**
 * Toggle a node type filter on/off and re-render the graph.
 */
function toggleFilter(type) {
  if (hiddenTypes.has(type)) {
    hiddenTypes.delete(type);
  } else {
    hiddenTypes.add(type);
  }
  // Update button visual state
  document.querySelectorAll(".filter-btn").forEach(btn => {
    const btnType = btn.dataset.type;
    if (hiddenTypes.has(btnType)) {
      btn.classList.remove("filter-on");
      btn.classList.add("filter-off");
    } else {
      btn.classList.remove("filter-off");
      btn.classList.add("filter-on");
    }
  });
  applyNodeFilter();
}

/**
 * Reset all filters (show all node types).
 */
function resetFilters() {
  hiddenTypes.clear();
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.classList.remove("filter-off");
    btn.classList.add("filter-on");
  });
  applyNodeFilter();
}

// ============================================================
// Initialization
// ============================================================

document.addEventListener("DOMContentLoaded", () => {
  loadStrategies();

  document.getElementById("runBtn").addEventListener("click", handleQuery);
  document.getElementById("fitBtn").addEventListener("click", () => {
    if (network) network.fit({ animation: true });
  });
  document.getElementById("detailClose").addEventListener("click", () => {
    document.getElementById("detailCard").style.display = "none";
  });

  // Allow Ctrl+Enter to submit
  document.getElementById("queryInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) handleQuery();
  });

  // Update skeleton + query placeholder + input label when strategy changes
  document.getElementById("strategySelect").addEventListener("change", (e) => {
    renderSkeleton(e.target.value);
    updateQueryPlaceholder(e.target.value);
    updateTopPathsLabel(e.target.value);
  });

  // Node type filter buttons
  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => toggleFilter(btn.dataset.type));
  });
  document.getElementById("filterResetBtn").addEventListener("click", resetFilters);

  // Top bar nav switching (Query / Upload views)
  setupTopbarNav();

  // Upload buttons
  document.getElementById("uploadCaseBtn").addEventListener("click", handleCaseUpload);
  document.getElementById("uploadLawBtn").addEventListener("click", handleLawUpload);

  // Tab switching (Knowledge Graph <-> Exact Paths <-> Strategy Skeleton)
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;

      // Update active tab button
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      // Show/hide tab content
      const tabGraph = document.getElementById("tabGraph");
      const tabPaths = document.getElementById("tabPaths");
      const tabSkeleton = document.getElementById("tabSkeleton");
      const graphControls = document.getElementById("graphControls");
      const pathsBadge = document.getElementById("pathsCount");
      const skeletonBadge = document.getElementById("skeletonStrategyName");

      // Hide all tabs first
      tabGraph.style.display = "none";
      tabGraph.classList.remove("active");
      tabPaths.style.display = "none";
      tabPaths.classList.remove("active");
      tabSkeleton.style.display = "none";
      tabSkeleton.classList.remove("active");
      graphControls.style.display = "none";
      pathsBadge.style.display = "none";
      skeletonBadge.style.display = "none";

      if (target === "graph") {
        tabGraph.style.display = "flex";
        tabGraph.classList.add("active");
        graphControls.style.display = "flex";
        if (network) setTimeout(() => network.fit({ animation: true }), 100);
      } else if (target === "paths") {
        tabPaths.style.display = "flex";
        tabPaths.classList.add("active");
        pathsBadge.style.display = "inline-block";
      } else {
        tabSkeleton.style.display = "flex";
        tabSkeleton.classList.add("active");
        skeletonBadge.style.display = "inline-block";
      }
    });
  });
});

// ============================================================
// API calls
// ============================================================

async function loadStrategies() {
  try {
    const res = await fetch("/api/strategies");
    const data = await res.json();
    const sel = document.getElementById("strategySelect");
    sel.innerHTML = "";
    let defaultStrategy = "";
    data.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.value;
      opt.textContent = s.label;
      // Default to issue_hub
      if (s.value === "issue_hub") {
        opt.selected = true;
        defaultStrategy = s.value;
      }
      sel.appendChild(opt);
    });
    // Render skeleton + set placeholder for the default strategy
    if (defaultStrategy) {
      renderSkeleton(defaultStrategy);
      updateQueryPlaceholder(defaultStrategy);
      updateTopPathsLabel(defaultStrategy);
    } else if (data.length > 0) {
      renderSkeleton(data[0].value);
      updateQueryPlaceholder(data[0].value);
      updateTopPathsLabel(data[0].value);
    }
  } catch (err) {
    console.error("Failed to load strategies", err);
  }
}

async function handleQuery() {
  const query = document.getElementById("queryInput").value.trim();
  if (!query) return;

  // Cancel any running LLM judge evaluation from the previous query
  _cancelActiveJudge();

  const strategy = document.getElementById("strategySelect").value;
  const topPaths = parseInt(document.getElementById("topkInput").value) || 1;
  const btn = document.getElementById("runBtn");

  // UI: loading
  btn.disabled = true;
  btn.textContent = "Running…";
  setStatus("Querying…", "working");
  document.getElementById("overlay").style.display = "flex";

  try {
    const res = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, strategy, top_paths: topPaths }),
    });
    const data = await res.json();

    if (!res.ok) {
      alert(data.error || "Query failed");
      setStatus("Error", "error");
      return;
    }

    // Store raw nodes, edges, and paths
    rawNodes = data.nodes;
    rawEdges = data.edges;
    rawPaths = data.paths || [];

    // Reset filters for new query
    hiddenTypes.clear();

    // Determine which filter categories are present in the graph
    const presentCategories = new Set();
    for (const n of rawNodes) {
      presentCategories.add(filterCategory(n.type));
    }

    // Show only filter buttons whose category has nodes in the graph
    document.querySelectorAll(".filter-btn").forEach(btn => {
      const btnType = btn.dataset.type;
      btn.classList.remove("filter-off");
      btn.classList.add("filter-on");
      btn.style.display = presentCategories.has(btnType) ? "" : "none";
    });
    // Show filter bar
    document.getElementById("filterBar").style.display = "flex";

    // Render results
    renderGraph(data.nodes, data.edges);
    lastStrategyUsed = data.strategy_used || "";
    renderExactPaths(data.paths || []);
    renderLLMResponse(data.llm_response, data.elapsed_s);
    renderStats(data.stats, data.strategy_used, data.nodes.length, data.edges.length, data.elapsed_s);
    setStatus(`Done in ${data.elapsed_s}s`, "ok");

    // Trigger LLM-as-Judge evaluation in the background (non-blocking)
    triggerLLMJudge(query, data.llm_response, data.contexts_for_judge || [], data.strategy_used);
  } catch (err) {
    console.error(err);
    alert("Network error — is the server running?");
    setStatus("Error", "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Query";
    document.getElementById("overlay").style.display = "none";
  }
}

// ============================================================
// Graph rendering (vis-network)
// ============================================================

function renderGraph(nodes, edges) {
  const container = document.getElementById("graphContainer");
  container.innerHTML = "";  // clear placeholder

  // Build vis datasets
  const visNodes = nodes.map((n) => {
    const col = NODE_COLORS[n.type] || DEFAULT_COLOR;
    const shape = NODE_SHAPES[n.type] || "dot";
    // Truncate title for display
    const displayTitle = n.title.length > 40 ? n.title.slice(0, 37) + "…" : n.title;
    const label = displayTitle;
    // Build hover tooltip with case info
    const caseInfo = n.case_name ? ` | Case: ${n.case_name}` : "";
    return {
      id: n.uuid,
      label: label,
      title: `[${n.type}] ${n.title}${caseInfo}`,  // hover tooltip
      shape: shape,
      size: shape === "dot" ? 18 : 16,
      color: { background: col.bg, border: col.border, highlight: { background: col.bg, border: "#fff" } },
      font: { color: col.font, size: 12, face: "Inter, sans-serif", multi: true },
      borderWidth: 2,
    };
  });

  // Deduplicate edges: keep at most 1 edge per source→target pair
  const seenEdgePairs = new Set();
  const dedupedEdges = [];
  for (const e of edges) {
    const key = `${e.source}|${e.target}`;
    if (!seenEdgePairs.has(key)) {
      seenEdgePairs.add(key);
      dedupedEdges.push(e);
    }
  }

  const visEdges = dedupedEdges.map((e, i) => {
    const rel = e.relationship || "RELATED";
    const isContext = rel === "CONTEXT_OF";
    const isHasNode = rel === "HAS_NODE";
    const isHasChild = rel === "HAS_CHILD";
    const isStructural = isContext || isHasNode || isHasChild;
    return {
      id: `e${i}`,
      from: e.source,
      to: e.target,
      label: isContext ? "context" : isHasNode ? "belongs to" : isHasChild ? "has child" : rel.replace(/_/g, " "),
      arrows: "to",
      color: { color: isStructural ? "#95a5a6" : "#444c63", highlight: "#6c5ce7" },
      font: { color: isStructural ? "#999" : "#666", size: 9, strokeWidth: 0 },
      smooth: { type: "dynamic", roundness: 0.1 },
      width: isHasChild ? 2.0 : isStructural ? 1.0 : 1.5,
      dashes: isContext ? [5, 5] : isHasNode ? [8, 4] : isHasChild ? [3, 3] : false,
    };
  });

  nodesDataset = new vis.DataSet(visNodes);
  edgesDataset = new vis.DataSet(visEdges);

  const options = {
    physics: {
      solver: "forceAtlas2Based",
      forceAtlas2Based: {
        gravitationalConstant: -50,
        centralGravity: 0.005,
        springLength: 160,
        springConstant: 0.06,
        damping: 0.4,
      },
      stabilization: { iterations: 200, fit: true },
    },
    interaction: {
      hover: true,
      tooltipDelay: 150,
      zoomView: true,
      dragView: true,
    },
    layout: { improvedLayout: true },
    edges: { selectionWidth: 2 },
  };

  network = new vis.Network(container, { nodes: nodesDataset, edges: edgesDataset }, options);

  // Node click → show detail
  network.on("click", (params) => {
    if (params.nodes.length > 0) {
      const uuid = params.nodes[0];
      showNodeDetail(uuid);
    }
  });

  // Update counter
  document.getElementById("nodeCount").textContent =
    `${nodes.length} nodes · ${dedupedEdges.length} edges`;
}

// ============================================================
// Node detail
// ============================================================

function showNodeDetail(uuid) {
  const node = rawNodes.find((n) => n.uuid === uuid);
  if (!node) return;

  document.getElementById("detailTitle").textContent = node.title;
  document.getElementById("detailType").textContent = node.type;
  document.getElementById("detailType").style.background =
    (NODE_COLORS[node.type] || DEFAULT_COLOR).bg;
  document.getElementById("detailLabel").textContent = node.label;
  // Show case name in the detail panel if available
  const caseEl = document.getElementById("detailCase");
  const caseRow = document.getElementById("detailCaseRow");
  if (caseEl && caseRow) {
    if (node.case_name) {
      caseEl.textContent = node.case_name;
      caseRow.style.display = "";
    } else {
      caseRow.style.display = "none";
    }
  }
  document.getElementById("detailContent").textContent = node.content || "(no content)";
  document.getElementById("detailCard").style.display = "block";
}

// ============================================================
// LLM Response
// ============================================================

function renderLLMResponse(text, elapsed) {
  const card = document.getElementById("responseCard");
  card.style.display = "block";
  document.getElementById("elapsedBadge").textContent = `${elapsed}s`;

  // Render markdown first
  const html = marked.parse(text || "_No response_");

  // Build node index for attribution (all context nodes are now in the graph)
  buildNodeTitleIndex(rawNodes);

  // Apply attribution wrapping
  const attributedHtml = wrapAttributions(html);

  const responseEl = document.getElementById("llmResponse");
  responseEl.innerHTML = attributedHtml;

  // Set up event delegation for hover/click on attribution spans
  setupAttributionDelegation(responseEl);

  // Show attribution legend if there are any attributed references
  const attrCount = responseEl.querySelectorAll(".attr-ref").length;
  const legend = document.getElementById("attrLegend");
  const typeLegend = document.getElementById("attrTypeLegend");
  if (legend) {
    legend.style.display = attrCount > 0 ? "flex" : "none";
    const countEl = document.getElementById("attrCount");
    if (countEl) countEl.textContent = attrCount;
  }
  if (typeLegend) {
    typeLegend.style.display = attrCount > 0 ? "flex" : "none";
  }
}

// ============================================================
// Stats
// ============================================================

function renderStats(stats, strategy, nodeCount, edgeCount, elapsed) {
  const card = document.getElementById("statsCard");
  card.style.display = "block";

  // Strategy badge
  const stratBadge = document.getElementById("strategyBadge");
  if (stratBadge) {
    const skeleton = STRATEGY_SKELETONS[strategy];
    stratBadge.textContent = skeleton ? skeleton.name : strategy;
    stratBadge.style.borderColor = "var(--accent)";
    stratBadge.style.color = "var(--accent-hi)";
  }

  // Key metrics
  document.getElementById("statNodes").textContent = nodeCount;
  document.getElementById("statEdges").textContent = edgeCount;
  document.getElementById("statLatency").textContent = `${elapsed}s`;

  // Strategy-specific breakdown
  const breakdown = document.getElementById("statsBreakdown");
  if (breakdown && stats) {
    let rows = [];

    // Common stats across strategies
    if (stats.total_nodes != null) {
      rows.push({ label: "Context Nodes", value: stats.total_nodes, icon: "🔵" });
    }

    // Strategy-specific stats
    if (strategy === "find_best_path") {
      if (stats.start_nodes_identified != null)
        rows.push({ label: "Start Nodes (Facts)", value: stats.start_nodes_identified, icon: "🟢" });
      if (stats.end_nodes_identified != null)
        rows.push({ label: "End Nodes (Conclusions)", value: stats.end_nodes_identified, icon: "⬡" });
      if (stats.total_paths_found != null)
        rows.push({ label: "Paths Found", value: stats.total_paths_found, icon: "🔗" });
      if (stats.paths_returned != null)
        rows.push({ label: "Paths Selected", value: stats.paths_returned, icon: "✅" });
    } else if (strategy === "issue_hub") {
      if (stats.issues_matched != null)
        rows.push({ label: "Issue Hubs", value: stats.issues_matched, icon: "🔺" });
      if (stats.facts_found != null)
        rows.push({ label: "Facts", value: stats.facts_found, icon: "🟢" });
      if (stats.rules_found != null)
        rows.push({ label: "Rules", value: stats.rules_found, icon: "🟣" });
      if (stats.interpretations_found != null)
        rows.push({ label: "Interpretations", value: stats.interpretations_found, icon: "🔵" });
      if (stats.law_nodes_found != null)
        rows.push({ label: "Law Nodes", value: stats.law_nodes_found, icon: "⭐" });
    } else if (strategy === "reasoning_chain") {
      if (stats.chains_built != null)
        rows.push({ label: "Chains Built", value: stats.chains_built, icon: "⛓️" });
      if (stats.applications_matched != null)
        rows.push({ label: "Applications", value: stats.applications_matched, icon: "🔻" });
      if (stats.facts_found != null)
        rows.push({ label: "Facts", value: stats.facts_found, icon: "🟢" });
      if (stats.rules_found != null)
        rows.push({ label: "Rules", value: stats.rules_found, icon: "🟣" });
      if (stats.issues_found != null)
        rows.push({ label: "Issues", value: stats.issues_found, icon: "🔺" });
      if (stats.interpretations_found != null)
        rows.push({ label: "Interpretations", value: stats.interpretations_found, icon: "🔵" });
      if (stats.conclusions_found != null)
        rows.push({ label: "Conclusions", value: stats.conclusions_found, icon: "⬡" });
    } else if (strategy === "find_similar_cases") {
      if (stats.source_cases != null)
        rows.push({ label: "Source Cases", value: stats.source_cases, icon: "📁" });
      if (stats.target_cases != null)
        rows.push({ label: "Target Cases", value: stats.target_cases, icon: "📂" });
      if (stats.law_nodes_found != null)
        rows.push({ label: "Shared Law Nodes", value: stats.law_nodes_found, icon: "⭐" });
      if (stats.source_irac_nodes != null)
        rows.push({ label: "Source IRAC Nodes", value: stats.source_irac_nodes, icon: "🔵" });
      if (stats.target_irac_nodes != null)
        rows.push({ label: "Target IRAC Nodes", value: stats.target_irac_nodes, icon: "🔵" });
    } else if (strategy === "find_from_law") {
      if (stats.law_nodes_found != null)
        rows.push({ label: "Law Nodes Found", value: stats.law_nodes_found, icon: "⭐" });
      if (stats.rules_referencing != null)
        rows.push({ label: "Rules Referencing", value: stats.rules_referencing, icon: "🟣" });
      if (stats.total_irac_nodes != null)
        rows.push({ label: "IRAC Nodes", value: stats.total_irac_nodes, icon: "🔵" });
    } else if (strategy === "law_tree_explorer") {
      if (stats.target_law_nodes != null)
        rows.push({ label: "Target Law Nodes", value: stats.target_law_nodes, icon: "⭐" });
      if (stats.tree_nodes_total != null)
        rows.push({ label: "Tree Nodes", value: stats.tree_nodes_total, icon: "🌳" });
      if (stats.ancestor_nodes != null)
        rows.push({ label: "Ancestors", value: stats.ancestor_nodes, icon: "⬆️" });
      if (stats.sibling_nodes != null)
        rows.push({ label: "Siblings", value: stats.sibling_nodes, icon: "↔️" });
      if (stats.descendant_nodes != null)
        rows.push({ label: "Descendants", value: stats.descendant_nodes, icon: "⬇️" });
      if (stats.issues_found != null)
        rows.push({ label: "Citing Issues", value: stats.issues_found, icon: "🔺" });
    }

    // Cases found (common to several strategies)
    if (stats.cases_found && Array.isArray(stats.cases_found) && stats.cases_found.length > 0) {
      rows.push({ label: "Cases", value: stats.cases_found.join(", "), icon: "📋", wide: true });
    }

    if (rows.length > 0) {
      let html = '<div class="stats-breakdown-grid">';
      for (const row of rows) {
        if (row.wide) {
          html += `<div class="stats-row stats-row-wide">
            <span class="stats-row-icon">${row.icon}</span>
            <span class="stats-row-label">${row.label}</span>
            <span class="stats-row-value stats-row-value-text">${row.value}</span>
          </div>`;
        } else {
          html += `<div class="stats-row">
            <span class="stats-row-icon">${row.icon}</span>
            <span class="stats-row-label">${row.label}</span>
            <span class="stats-row-value">${row.value}</span>
          </div>`;
        }
      }
      html += '</div>';
      breakdown.innerHTML = html;
    } else {
      breakdown.innerHTML = '';
    }
  }

  // Raw JSON (collapsible)
  const summary = {
    strategy: strategy,
    nodes_retrieved: nodeCount,
    edges_retrieved: edgeCount,
    elapsed_s: elapsed,
    ...stats,
  };
  delete summary.exploration_graph;
  document.getElementById("statsContent").textContent = JSON.stringify(summary, null, 2);
}

// ============================================================
// LLM-as-Judge (async background evaluation)
// ============================================================

let _judgeInterval = null;
let _currentJudgeJobId = null;

function _cancelActiveJudge() {
  // Stop frontend polling
  if (_judgeInterval) {
    clearInterval(_judgeInterval);
    _judgeInterval = null;
  }
  // Tell backend to cancel the running job
  if (_currentJudgeJobId) {
    fetch("/api/llm-judge/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: _currentJudgeJobId }),
    }).catch(() => {});
    _currentJudgeJobId = null;
  }
}

function triggerLLMJudge(question, answer, contexts, strategy) {
  const section = document.getElementById("judgeSection");
  const loading = document.getElementById("judgeLoading");
  const results = document.getElementById("judgeResults");
  const errorEl = document.getElementById("judgeError");

  // Cancel any previously running judge evaluation
  _cancelActiveJudge();

  // Reset UI
  section.style.display = "block";
  loading.style.display = "flex";
  results.style.display = "none";
  errorEl.style.display = "none";
  document.getElementById("judgeLoadingText").textContent = "Evaluating faithfulness...";
  document.getElementById("ragasCard").style.display = "none";
  document.getElementById("deepevalCard").style.display = "none";

  // Fire the async evaluation
  fetch("/api/llm-judge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, answer, contexts, strategy }),
  })
    .then((res) => res.json())
    .then((data) => {
      if (data.error) {
        loading.style.display = "none";
        errorEl.style.display = "block";
        document.getElementById("judgeErrorText").textContent = data.error;
        return;
      }
      // Track and start polling
      _currentJudgeJobId = data.job_id;
      _pollJudgeStatus(data.job_id);
    })
    .catch((err) => {
      console.error("LLM Judge trigger error:", err);
      loading.style.display = "none";
      errorEl.style.display = "block";
      document.getElementById("judgeErrorText").textContent = "Failed to start evaluation";
    });
}

function _pollJudgeStatus(jobId) {
  const loading = document.getElementById("judgeLoading");
  const loadingText = document.getElementById("judgeLoadingText");
  const results = document.getElementById("judgeResults");
  const errorEl = document.getElementById("judgeError");

  _judgeInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/llm-judge/status/${jobId}`);
      const data = await res.json();

      // Update loading text with progress
      if (data.message) {
        loadingText.textContent = data.message;
      }

      if (data.status === "done") {
        clearInterval(_judgeInterval);
        _judgeInterval = null;
        loading.style.display = "none";
        results.style.display = "block";

        // Show RAGAS score
        if (data.ragas != null) {
          const ragasCard = document.getElementById("ragasCard");
          ragasCard.style.display = "flex";
          const pct = (data.ragas * 100).toFixed(1);
          document.getElementById("ragasScore").textContent = `${pct}%`;
          document.getElementById("ragasFill").style.width = `${pct}%`;
        }

        // Show DeepEval score
        if (data.deepeval != null) {
          const deepevalCard = document.getElementById("deepevalCard");
          deepevalCard.style.display = "flex";
          const pct = (data.deepeval * 100).toFixed(1);
          document.getElementById("deepevalScore").textContent = `${pct}%`;
          document.getElementById("deepevalFill").style.width = `${pct}%`;
        }
      } else if (data.status === "cancelled") {
        // Job was cancelled (new query or new evaluation started)
        clearInterval(_judgeInterval);
        _judgeInterval = null;
        _currentJudgeJobId = null;
        loading.style.display = "none";
        // Hide the entire judge section since results are stale
        document.getElementById("judgeSection").style.display = "none";
      } else if (data.status === "error") {
        clearInterval(_judgeInterval);
        _judgeInterval = null;
        loading.style.display = "none";
        errorEl.style.display = "block";
        document.getElementById("judgeErrorText").textContent =
          data.error || data.message || "Evaluation failed";
      }
    } catch (err) {
      console.error("Judge poll error:", err);
    }
  }, 3000);
}

// ============================================================
// Helpers
// ============================================================

function setStatus(msg, level) {
  const el = document.getElementById("status");
  el.textContent = msg;
  el.style.color =
    level === "ok" ? "#00b894" :
    level === "error" ? "#e17055" :
    level === "working" ? "#fdcb6e" : "#8a8fa8";
}

// ============================================================
// Upload Section
// ============================================================

let _pollInterval = null;

/**
 * Set up top bar navigation to switch between Query and Upload views.
 */
function setupTopbarNav() {
  const navBtns = document.querySelectorAll(".topbar-nav-btn");
  const appContainer = document.getElementById("appContainer");
  const uploadPage = document.getElementById("uploadPage");
  if (!navBtns.length || !appContainer || !uploadPage) return;

  navBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.view;

      // Update active button
      navBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");

      // Toggle views
      if (target === "upload") {
        appContainer.style.display = "none";
        uploadPage.style.display = "block";
      } else {
        appContainer.style.display = "flex";
        uploadPage.style.display = "none";
        // Re-fit graph when switching back
        if (network) setTimeout(() => network.fit({ animation: true }), 100);
      }
    });
  });
}

/**
 * Show upload job status and start polling.
 */
function startJobPolling(jobId, label) {
  const statusEl = document.getElementById("uploadStatus");
  const iconEl = document.getElementById("uploadStatusIcon");
  const textEl = document.getElementById("uploadStatusText");
  const detailEl = document.getElementById("uploadStatusDetail");
  const fillEl = document.getElementById("uploadProgressFill");

  statusEl.style.display = "block";
  statusEl.className = "upload-status";
  iconEl.textContent = "⏳";
  textEl.textContent = `Processing ${label}...`;
  detailEl.textContent = "Starting...";
  fillEl.style.width = "0%";
  fillEl.classList.remove("error");

  // Disable upload buttons while a job is running
  document.getElementById("uploadCaseBtn").disabled = true;
  document.getElementById("uploadLawBtn").disabled = true;

  if (_pollInterval) clearInterval(_pollInterval);

  _pollInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/upload/status/${jobId}`);
      const data = await res.json();

      fillEl.style.width = `${data.progress || 0}%`;
      detailEl.textContent = data.message || "";

      if (data.status === "done") {
        clearInterval(_pollInterval);
        _pollInterval = null;
        iconEl.textContent = "✅";
        textEl.textContent = `${label} uploaded successfully!`;
        statusEl.classList.add("status-done");
        fillEl.style.width = "100%";
        document.getElementById("uploadCaseBtn").disabled = false;
        document.getElementById("uploadLawBtn").disabled = false;
      } else if (data.status === "error") {
        clearInterval(_pollInterval);
        _pollInterval = null;
        iconEl.textContent = "❌";
        textEl.textContent = `${label} upload failed`;
        detailEl.textContent = data.error || data.message || "Unknown error";
        statusEl.classList.add("status-error");
        fillEl.classList.add("error");
        fillEl.style.width = "100%";
        document.getElementById("uploadCaseBtn").disabled = false;
        document.getElementById("uploadLawBtn").disabled = false;
      } else {
        iconEl.textContent = "⏳";
        textEl.textContent = `Processing ${label}...`;
      }
    } catch (err) {
      console.error("Poll error:", err);
    }
  }, 2000);
}

/**
 * Handle case upload.
 */
async function handleCaseUpload() {
  const fileInput = document.getElementById("caseFileInput");
  const nameInput = document.getElementById("caseNameInput");
  const caseName = nameInput.value.trim();
  const file = fileInput.files[0];

  if (!file) { alert("Please select an Excel file."); return; }
  if (!caseName) { alert("Please enter a case name."); return; }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("case_name", caseName);

  try {
    const res = await fetch("/api/upload/case", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      alert(data.error || "Upload failed");
      return;
    }

    startJobPolling(data.job_id, `Case: ${caseName}`);

    // Clear inputs
    fileInput.value = "";
    nameInput.value = "";
  } catch (err) {
    console.error("Case upload error:", err);
    alert("Network error — is the server running?");
  }
}

/**
 * Handle law upload.
 */
async function handleLawUpload() {
  const fileInput = document.getElementById("lawFileInput");
  const nameInput = document.getElementById("lawNameInput");
  const startPage = parseInt(document.getElementById("lawStartPage").value) || 1;
  const endPage = parseInt(document.getElementById("lawEndPage").value) || 0;
  const docName = nameInput.value.trim();
  const file = fileInput.files[0];

  if (!file) { alert("Please select a PDF file."); return; }
  if (!docName) { alert("Please enter a document name."); return; }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("document_name", docName);
  formData.append("start_page", startPage);
  formData.append("end_page", endPage);

  try {
    const res = await fetch("/api/upload/law", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      alert(data.error || "Upload failed");
      return;
    }

    startJobPolling(data.job_id, `Law: ${docName}`);

    // Clear inputs
    fileInput.value = "";
    nameInput.value = "";
  } catch (err) {
    console.error("Law upload error:", err);
    alert("Network error — is the server running?");
  }
}
