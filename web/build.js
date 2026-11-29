// build.js — fills web/index.template.html and writes web/dist/index.html.
// The data it shows is already in web/dist/data/{city}/ (pipeline/08_export.py).
// No dependencies. Set MAPBOX_TOKEN to a public token; CITY defaults to chennai.
const fs = require('fs');
const path = require('path');

function fail(message) {
  console.error(`Error: ${message}`);
  process.exit(1);
}

const token = process.env.MAPBOX_TOKEN;
if (!token) fail('MAPBOX_TOKEN environment variable is not set.');
// The token is sent to every visitor, so a secret token must never get in.
if (!/^pk\.[A-Za-z0-9._-]+$/.test(token)) {
  fail('MAPBOX_TOKEN must be a public Mapbox token (it starts with "pk.").');
}

const city = process.env.CITY || 'chennai';
if (!/^[a-z][a-z0-9_]*$/.test(city)) fail(`"${city}" is not a valid city id.`);

const dist = path.join(__dirname, 'dist');
const data = path.join(dist, 'data', city);
for (const name of ['summary.json', 'stations.geojson', 'networks']) {
  if (!fs.existsSync(path.join(data, name))) {
    fail(`${path.join(data, name)} is missing. Run: python pipeline/08_export.py --city ${city}`);
  }
}
const summary = JSON.parse(fs.readFileSync(path.join(data, 'summary.json'), 'utf8'));

const escapeHTML = text => String(text).replace(/[&<>]/g, c => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

let page = fs.readFileSync(path.join(__dirname, 'index.template.html'), 'utf8');
for (const [placeholder, value] of [
  ['YOUR_MAPBOX_TOKEN', token],
  ['__CITY__', city],
  ['__PAGE_TITLE__', escapeHTML(summary.map.title)],
]) {
  if (!page.includes(placeholder)) {
    fail(`placeholder ${placeholder} not found in index.template.html.`);
  }
  page = page.split(placeholder).join(value);
}

fs.writeFileSync(path.join(dist, 'index.html'), page, 'utf8');
console.log(`web/dist/index.html written for ${city} with the Mapbox token injected.`);
