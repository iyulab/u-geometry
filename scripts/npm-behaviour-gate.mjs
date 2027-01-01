// Binding behaviour gate: errors and absent values as a JS caller sees them.
//
// An import-only smoke test proves the package loads, not that any binding
// answers with the documented shape. The host-target tests never build a JS
// `Error` and serialize with serde_json, so what is only observable against
// the built package is whether a refusal arrives as an `Error` carrying
// `code` and its fields, and an absent value as `null` rather than
// `undefined` or `NaN`.
//
//   PKG_NAME=<package-name> node scripts/npm-behaviour-gate.mjs
//
// Run it from a directory where the package is installed -- the publish
// workflow's smoke directory, or any directory with a local build under
// node_modules. The package is resolved from the working directory, not from
// this file. The publish workflow runs it after the README examples and before
// `npm publish`; keeping the assertions in a file rather than in the workflow
// means the same checks can run against a local build before the push that
// publishes, so an assertion the engine no longer satisfies is found there.

import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const pkg = process.env.PKG_NAME
if (!pkg) {
  console.error('usage: PKG_NAME=<package-name> node npm-behaviour-gate.mjs')
  process.exit(2)
}
const requireFromCwd = createRequire(join(process.cwd(), 'noop.js'))
const m = await import(pathToFileURL(requireFromCwd.resolve(pkg)).href)
let checks = 0
const ok = (c, msg) => { checks++; if (!c) throw new Error(msg) }
const refusal = (f) => { try { f() } catch (e) { return e } return null }


const square = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }]
const hole = [{ x: 3, y: 3 }, { x: 7, y: 3 }, { x: 7, y: 7 }, { x: 3, y: 7 }]

// A result arrives as plain objects with the documented keys.
let circles = m.inscribed_circles(square)
ok(circles.length === 1 && circles[0].radius === 5 && circles[0].center.x === 5 && circles[0].center.y === 5,
  `largest circle of a square: ${JSON.stringify(circles)}`)
circles = m.inscribed_circles(square, [hole], 4)
ok(circles.length === 4 && circles.every((c) => Math.abs(c.radius - 3 * Math.SQRT2 / (1 + Math.SQRT2)) < 1e-2),
  `corner circles beside a hole: ${JSON.stringify(circles)}`)
ok(m.inscribed_circles(square, undefined, 0).length === 0, 'max_circles 0 is an empty list')
ok(m.inscribed_circles(square, null, 2, 0.5).length === 2, 'null holes is no holes')

// A refusal is an Error with a stable code and the values behind it.
let e = refusal(() => m.polygon_bounds([]))
ok(e instanceof Error, 'a refusal must be an Error')
ok(e.code === 'empty_input' && e.parameter === 'points', `code=${e.code} parameter=${e.parameter}`)
ok(typeof e.message === 'string' && e.message.length > 0, `message=${e.message}`)

e = refusal(() => m.inscribed_circles([{ x: 0, y: 0 }, { x: 1, y: 1 }]))
ok(e.code === 'insufficient_data' && e.parameter === 'exterior' && e.min === 3 && e.got === 2,
  `code=${e.code} parameter=${e.parameter} min=${e.min} got=${e.got}`)
e = refusal(() => m.inscribed_circles([{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 2 }]))
ok(e.code === 'degenerate_data' && e.parameter === 'exterior', `code=${e.code} parameter=${e.parameter}`)

// A closed bound is `min`, an open one `exclusive_min` -- never both.
e = refusal(() => m.inscribed_circles(square, null, -1))
ok(e.code === 'parameter_out_of_range' && e.parameter === 'max_circles' && e.min === 0 && e.got === -1 && e.exclusive_min === undefined,
  `code=${e.code} min=${e.min} got=${e.got} exclusive_min=${e.exclusive_min}`)
e = refusal(() => m.inscribed_circles(square, null, 1, 0))
ok(e.code === 'parameter_out_of_range' && e.parameter === 'precision' && e.exclusive_min === 0 && e.got === 0 && e.min === undefined,
  `code=${e.code} exclusive_min=${e.exclusive_min} got=${e.got} min=${e.min}`)

// A count that is not whole is the wrong shape, not out of range.
e = refusal(() => m.inscribed_circles(square, null, 2.5))
ok(e.code === 'malformed_input' && e.parameter === 'max_circles', `code=${e.code} parameter=${e.parameter}`)

// A point is an object; a pair of numbers is not read as one.
e = refusal(() => m.convex_hull([{ x: 0, y: 0 }, [1, 0], { x: 0, y: 1 }]))
ok(e instanceof Error && e.code === 'malformed_input' && e.parameter === 'points' && e.index === 1, `a pair as a point: ${e && e.code} ${e && e.parameter}@${e && e.index}`)

// A non-finite number is named where it sits, however deep.
e = refusal(() => m.inscribed_circles(square, [[{ x: 1, y: Infinity }]]))
ok(e.code === 'value_not_finite' && e.parameter === 'holes[0][0].y', `code=${e.code} parameter=${e.parameter}`)
e = refusal(() => m.inscribed_circles(square, null, 1, NaN))
ok(e.code === 'value_not_finite' && e.parameter === 'precision', `code=${e.code} parameter=${e.parameter}`)
// The same place has the same name whichever reason refuses it.
for (const [y, code] of [[NaN, 'value_not_finite'], [null, 'malformed_input']]) {
  e = refusal(() => m.point_in_polygon({ x: 1, y }, square))
  ok(e.code === code && e.parameter === 'point.y', `point.y ${y}: code=${e.code} parameter=${e.parameter}`)
}

// Every code thrown above is in the published catalog.
const published = new Set(m.codes().refusals.map((r) => r.code))
for (const code of ['empty_input', 'insufficient_data', 'degenerate_data', 'parameter_out_of_range', 'malformed_input', 'value_not_finite']) {
  ok(published.has(code), `codes() lacks ${code}`)
}

console.log(`behaviour gate: ${checks} checks passed`)
