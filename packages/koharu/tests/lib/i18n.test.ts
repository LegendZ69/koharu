import { describe, expect, it } from 'vitest'

import i18n, { nativeNames, supportedLanguages } from '@/lib/i18n'

describe('interface language', () => {
  it('initializes with en-US as the sole supported locale', () => {
    expect(supportedLanguages).toEqual(['en-US'])
    expect(nativeNames).toEqual({ 'en-US': 'English' })
    expect(i18n.resolvedLanguage).toBe('en-US')
  })
})
