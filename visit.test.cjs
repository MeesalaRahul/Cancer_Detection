const test = require('node:test'),
  assert = require('node:assert/strict')
const { visitAdvice, budget } = require('./web/visit.js')
test('emergency answers override other advice and no combination confirms a diagnosis', () => {
  for (let i = 0; i < 6561; i++) {
    const answers = Array.from(
      { length: 8 },
      (_, j) => ['Yes', 'No', 'Unsure'][Math.floor(i / 3 ** j) % 3],
    )
    const [title, body] = visitAdvice(answers)
    if (answers[0] === 'Yes') assert.match(title, /emergency/)
    else if (answers.slice(1, 3).includes('Yes')) assert.match(title, /urgent/)
    assert.doesNotMatch(title + body, /cancer confirmed|cancer.free|survival|[0-9]%/i)
  }
})
test('cost calculation respects blank fields, paise, limits and coverage', () => {
  assert.equal(budget(['', '', '', '']), null)
  assert.equal(budget(['1.11', '22000.20', '', '11.1']), 21990.21)
  assert.equal(budget(['0', '50', '', '70']), 0)
  assert.throws(() => budget(['-1', '', '', '']))
})
