// Parity check for the bot shield: the app's sessionFeatures() vs the notebook's visit_features() on simulated visits.
// Cases come from notebook/sections/s05_bot_filter.py (tests/bot_parity_cases.json). Usage: node tests/test_bot_parity.mjs
import fs from 'fs';
const html = fs.readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const M = JSON.parse(html.match(/<script id="models" type="application\/json">([\s\S]*?)<\/script>/)[1]);
const src = html.match(/function sessionFeatures\([\s\S]*?\n}\n/)[0] + html.match(/function botScore\([^\n]*\n/)[0];
const sigmoid = z => 1 / (1 + Math.exp(-z));
const { sessionFeatures, botScore } = new Function('M', 'sigmoid', src + 'return { sessionFeatures, botScore };')(M, sigmoid);
const cases = JSON.parse(fs.readFileSync(new URL('./bot_parity_cases.json', import.meta.url)));
let maxd = 0, agree = 0;
for (const c of cases) {
  const f = sessionFeatures(c.ev, c.scroll, 0);
  f.forEach((v, i) => { maxd = Math.max(maxd, Math.abs(v - c.feat[i])); });
  const flagJs = botScore(f) >= M.bot.threshold, flagPy = botScore(c.feat) >= M.bot.threshold;
  agree += flagJs === flagPy;
}
console.log(`cases ${cases.length}: max feature difference ${maxd.toExponential(2)}, same decision ${agree}/${cases.length}`);
if (maxd > 1e-9 || agree !== cases.length) process.exit(1);
