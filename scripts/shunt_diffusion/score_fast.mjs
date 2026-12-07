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
  return {
    ok: true,
    meanVerseIso: drift.meanVerseIso,
    meanWin3Iso: drift.meanWin3Iso,
    transitionIso: drift.transitionIso,
    termConsistencyRate: drift.termConsistencyRate,
    flaggedVerses: drift.flaggedVerses || [],
    termSplits: (drift.termSplits || []).map((ts) => ({
      sourceWord: ts.sourceWord,
      dominantTarget: ts.dominantTarget,
      formCounts: ts.formCounts,
      verseIndices: ts.verseIndices,
      missingIndices: ts.missingIndices,
    })),
    spanFlags,
  };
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
