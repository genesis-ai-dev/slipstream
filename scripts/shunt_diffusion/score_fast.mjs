import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const FASTNAT_DIST =
  process.env.FASTNAT_DIST ||
  path.join(os.homedir(), "frontierrnd", "fastnat", "dist", "index.js");
const FASTISO_DIST =
  process.env.FASTISO_DIST ||
  path.join(os.homedir(), "frontierrnd", "translation-consistency", "dist", "index.js");

const { createScorer: createNat } = await import(pathToFileURL(FASTNAT_DIST).href);
const { createScorer: createIso, chrfPP } = await import(pathToFileURL(FASTISO_DIST).href);

let natScorer = null;
let isoScorer = null;

function disposeScorers() {
  if (natScorer) {
    try {
      natScorer.dispose();
    } catch {}
    natScorer = null;
  }
  if (isoScorer) {
    try {
      isoScorer.dispose();
    } catch {}
    isoScorer = null;
  }
}

async function handleInit(req) {
  disposeScorers();
  const rawTargets = Array.isArray(req.support_targets) ? req.support_targets : [];
  const targets = rawTargets.map((s) => String(s || "").trim()).filter((s) => s.length > 0);
  while (targets.length > 0 && targets.length < 8) {
    targets.push(targets[targets.length % rawTargets.length] || targets[0]);
  }
  const rawPairs = Array.isArray(req.support_pairs) ? req.support_pairs : [];
  const pairs = rawPairs
    .map((p) => ({
      source: String(p?.source || "").trim(),
      target: String(p?.target || "").trim(),
    }))
    .filter((p) => p.source.length > 0 && p.target.length > 0);

  natScorer = await createNat(targets, { indexCap: 4000, maxCal: 200, seed: 42 });
  isoScorer = await createIso(pairs, {
    version: "latest",
    indexCap: 1000,
    maxLexicalPairs: 12000,
  });
  return {
    ok: true,
    natCorpusSize: natScorer.corpusSize,
    isoCorpusSize: isoScorer.corpusSize,
    isoLexicalSize: isoScorer.lexicalSize,
  };
}

async function handleShuntFeedback(req) {
  if (!natScorer || !isoScorer) {
    throw new Error("Scorers not initialized");
  }
  const sources = (req.sources || []).map((s) => String(s || ""));
  const drafts = (req.drafts || []).map((s) => String(s || "").trim() || "...");
  const drift = isoScorer.scanPassageDrift(sources, drafts);
  const spanFlags = drafts.map((d) => {
    const rep = natScorer.localizeSpans(d);
    return {
      conformalP: rep.conformalP,
      flags: (rep.flags || []).map((f) => ({
        kind: f.kind,
        token: f.token,
        tokenIndex: f.tokenIndex,
        score: f.score,
      })),
    };
  });
  const isoSpans = sources.map((src, idx) => {
    const rep = isoScorer.localizeSpans(src, drafts[idx]);
    return {
      baseScore: rep.baseScore,
      worstSpanText: rep.worstSpanText || "",
      worstSpanGain: rep.worstSpanGain || 0.0,
      missingTerms: (rep.missingTerms || []).map((m) => ({
        sourceTerm: m.sourceTerm,
        expectedTarget: m.expectedTarget,
      })),
      foreignTokens: (rep.foreignTokens || []).map((f) => ({
        tokenIndex: f.tokenIndex,
        token: f.token,
        score: f.score,
      })),
    };
  });
  return {
    ok: true,
    meanVerseIso: drift.meanVerseIso,
    meanWin3Iso: drift.meanWin3Iso,
    transitionIso: drift.transitionIso,
    termConsistencyRate: drift.termConsistencyRate,
    flaggedVerses: drift.flaggedVerses || [],
    verseIsoScores: drift.verseIsoScores || [],
    shuntedVerseScores: drift.shuntedVerseScores || [],
    contextBleedScores: drift.contextBleedScores || [],
    boundaryShiftIndices: drift.boundaryShiftIndices || [],
    termSplits: (drift.termSplits || []).map((ts) => ({
      sourceWord: ts.sourceWord,
      dominantTarget: ts.dominantTarget,
      formCounts: ts.formCounts,
      verseIndices: ts.verseIndices,
      missingIndices: ts.missingIndices,
    })),
    spanFlags,
    isoSpans,
  };
}

async function handleScoreCandidates(req) {
  if (!natScorer || !isoScorer) {
    throw new Error("Scorers not initialized");
  }
  const sources = (req.sources || []).map((s) => String(s || ""));
  const candsPerVerse = Array.isArray(req.candidates_per_verse) ? req.candidates_per_verse : [];
  const isoWeight = typeof req.iso_weight === "number" ? req.iso_weight : 0.45;
  const doStitch = req.stitch !== false;
  const doSwap = req.glossary_swap !== false;

  const verses = [];
  for (let i = 0; i < sources.length; i++) {
    const src = sources[i];
    const origCands = (candsPerVerse[i] || []).map((c) => String(c || "").trim());
    const safeCands = origCands.map((c) => (c.length > 0 ? c : "..."));
    if (safeCands.length === 0) {
      verses.push({
        iso: [],
        nat: [],
        e1IsoMbrText: "",
        e1IsoMbrIdx: 0,
        e2StitchText: "",
        e2EditsApplied: 0,
        stitchedIso: null,
        stitchedNat: null,
        natPickText: "",
        natPickIdx: 0,
      });
      continue;
    }

    const isoBatch = isoScorer.scoreBatch(src, safeCands).map((b) => ({
      total: b.total,
      residual: b.residual,
      conformalP: typeof b.conformalP === "number" ? b.conformalP : 0.5,
      clonePenalty: b.clonePenalty,
      repPenalty: b.repPenalty,
      diagnostics: b.diagnostics || [],
    }));
    const natBatch = natScorer.scoreBatch(safeCands).map((b) => ({
      total: b.total,
      conformalP: b.conformalP,
      loopPenalty: b.loopPenalty,
      diagnostics: b.diagnostics || [],
    }));

    const pick1 = isoScorer.pickBest(src, safeCands, {
      isoWeight,
      stitch: false,
      glossarySwap: false,
    });
    const pick2 = isoScorer.pickBest(src, safeCands, {
      isoWeight,
      stitch: doStitch,
      glossarySwap: doSwap,
    });
    const natPick = natScorer.pickBest(safeCands, { mode: "mbr_gated" });

    const e1Text =
      origCands[pick1.bestIndex] !== undefined ? origCands[pick1.bestIndex] : pick1.bestText;
    const stitchedRaw = String(pick2.bestText || "").trim();
    const stitchedClean = stitchedRaw === "..." ? "" : stitchedRaw;
    let stitchedIso = null;
    let stitchedNat = null;
    if (stitchedClean.length > 0 && !origCands.includes(stitchedClean)) {
      const si = isoScorer.score(src, stitchedClean);
      const sn = natScorer.score(stitchedClean);
      stitchedIso = {
        total: si.total,
        residual: si.residual,
        conformalP: typeof si.conformalP === "number" ? si.conformalP : 0.5,
        clonePenalty: si.clonePenalty,
        repPenalty: si.repPenalty,
        diagnostics: si.diagnostics || [],
      };
      stitchedNat = {
        total: sn.total,
        conformalP: sn.conformalP,
        loopPenalty: sn.loopPenalty,
        diagnostics: sn.diagnostics || [],
      };
    }

    // Also include pairwise MBR scores ordered matching safeCands
    const mbrScores = new Array(safeCands.length).fill(0.0);
    for (const r of pick1.ranked || []) {
      if (r.index >= 0 && r.index < safeCands.length) {
        mbrScores[r.index] = r.mbrScore;
      }
    }

    verses.push({
      iso: isoBatch,
      nat: natBatch,
      mbrScores,
      e1IsoMbrText: e1Text,
      e1IsoMbrIdx: pick1.bestIndex,
      e2StitchText: stitchedClean,
      e2EditsApplied: pick2.editsApplied || 0,
      stitchedIso,
      stitchedNat,
      natPickText:
        origCands[natPick.bestIndex] !== undefined ? origCands[natPick.bestIndex] : natPick.bestText,
      natPickIdx: natPick.bestIndex,
    });
  }
  return { ok: true, verses };
}

async function handleScoreWindow3(req) {
  if (!isoScorer) {
    throw new Error("Scorer not initialized");
  }
  const triplets = Array.isArray(req.triplets) ? req.triplets : [];
  const scores = [];
  for (const t of triplets) {
    const srcs = (t.sources || []).map((s) => String(s || ""));
    const drfs = (t.drafts || []).map((s) => String(s || "").trim() || "...");
    const dr = isoScorer.scanPassageDrift(srcs, drfs);
    const sh = dr.shuntedVerseScores || [];
    const mid = Math.floor(drfs.length / 2);
    scores.push(mid < sh.length ? sh[mid] : dr.meanWin3Iso);
  }
  return { ok: true, scores };
}

async function handleEvalDrafts(req) {
  if (!natScorer || !isoScorer) {
    throw new Error("Scorers not initialized");
  }
  const items = Array.isArray(req.items) ? req.items : [];
  const results = [];
  for (const item of items) {
    const sources = (item.sources || []).map((s) => String(s || ""));
    const cleanDrafts = (item.clean_drafts || item.drafts || []).map(
      (s) => String(s || "").trim() || "..."
    );
    const refs = (item.references || []).map((s) => String(s || ""));

    const natPassage = natScorer.scorePassage(cleanDrafts);
    const isoDrift = isoScorer.scanPassageDrift(sources, cleanDrafts);

    let chrfAllSum = 0;
    let chrfFilledSum = 0;
    let chrfCount = 0;
    let nonEmptyCount = 0;
    for (let i = 0; i < refs.length; i++) {
      const ref = refs[i] || "";
      const hyp = (item.clean_drafts ? item.clean_drafts[i] : item.drafts[i]) || "";
      const hypClean = String(hyp).replace(/\[___:[^\]]*\]/g, " ").replace(/\s+/g, " ").trim();
      const score = hypClean.length > 0 ? await chrfPP(hypClean, ref) : 0.0;
      chrfAllSum += score;
      chrfCount += 1;
      if (hypClean.length > 0 && hypClean !== "...") {
        chrfFilledSum += score;
        nonEmptyCount += 1;
      }
    }

    results.push({
      name: item.name,
      chrfAll: chrfCount > 0 ? chrfAllSum / chrfCount : 0.0,
      chrfFilled: nonEmptyCount > 0 ? chrfFilledSum / nonEmptyCount : 0.0,
      fastnatMean: natPassage.meanTotal,
      fastnatMedian: natPassage.medianTotal,
      fastnatConformalP: natPassage.meanConformalP,
      fastnatFlagged: (natPassage.flaggedIndices || []).length,
      fastisoVerse: isoDrift.meanVerseIso,
      fastisoWin3: isoDrift.meanWin3Iso,
      fastisoTransition: isoDrift.transitionIso,
      fastisoTermCons: isoDrift.termConsistencyRate,
      fastisoTermSplits: (isoDrift.termSplits || []).length,
      fastisoFlagged: (isoDrift.flaggedVerses || []).length,
    });
  }
  return { ok: true, results };
}

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      process.stdout.write(JSON.stringify({ ok: false, error: String(err) }) + "\n");
      continue;
    }

    try {
      let resp;
      if (req.cmd === "init") {
        resp = await handleInit(req);
      } else if (req.cmd === "shunt_feedback") {
        resp = await handleShuntFeedback(req);
      } else if (req.cmd === "score_candidates") {
        resp = await handleScoreCandidates(req);
      } else if (req.cmd === "score_window3") {
        resp = await handleScoreWindow3(req);
      } else if (req.cmd === "eval_drafts") {
        resp = await handleEvalDrafts(req);
      } else if (req.cmd === "close") {
        disposeScorers();
        process.stdout.write(JSON.stringify({ ok: true }) + "\n");
        break;
      } else {
        resp = { ok: false, error: `Unknown cmd: ${req.cmd}` };
      }
      process.stdout.write(JSON.stringify(resp) + "\n");
    } catch (err) {
      process.stdout.write(
        JSON.stringify({ ok: false, error: err && err.stack ? err.stack : String(err) }) + "\n"
      );
    }
  }
  disposeScorers();
}

main().catch((err) => {
  console.error(err);
  disposeScorers();
  process.exit(1);
});
