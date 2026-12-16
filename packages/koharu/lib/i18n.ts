'use client'

// FormatJS's DisplayNames in place of Chromium's, whose ICU data keeps only the names of languages
// Chromium's own interface offers and so leaves some out, such as Tibetan; FormatJS carries CLDR's
// whole set for English.
import '@formatjs/intl-displaynames/polyfill-force.js'
import '@formatjs/intl-displaynames/locale-data/en.js'
import i18n, { type Resource } from 'i18next'
import { initReactI18next } from 'react-i18next'

import enUS from '@/public/locales/en-US/translation.json'

export const resources = {
  'en-US': { translation: enUS },
} satisfies Resource

export type SupportedLanguage = keyof typeof resources

// Every key the interface translates is en-US's, which `tsc` checks.
declare module 'i18next' {
  interface CustomTypeOptions {
    resources: (typeof resources)['en-US']
  }
}

export const supportedLanguages = Object.keys(resources) as SupportedLanguage[]

export const cldrLocales: Partial<Record<string, string>> = {}

/** Language names in the interface language `display`, from CLDR. */
export function displayNames(display: string) {
  return new Intl.DisplayNames([cldrLocales[display] ?? display], { type: 'language' })
}

/** Script names in the interface language `display`, from CLDR. The Han scripts go by Chinese's
 * name in them, as Simplified Chinese, since CLDR's script names call them only Simplified and
 * Traditional. */
export function scriptNames(display: string) {
  const locale = [cldrLocales[display] ?? display]
  const scripts = new Intl.DisplayNames(locale, { type: 'script' })
  const languages = new Intl.DisplayNames(locale, { type: 'language' })
  return {
    of: (code: string) =>
      code === 'Hans' || code === 'Hant' ? languages.of(`zh-${code}`) : scripts.of(code),
  }
}

/** Each interface language by its own name, capitalized as a menu's item begins. */
export const nativeNames = Object.fromEntries(
  supportedLanguages.map((language) => {
    const tag = new Intl.Locale(language).language
    const name = displayNames(language).of(tag) ?? language
    return [language, name.charAt(0).toLocaleUpperCase(language) + name.slice(1)]
  }),
) as Record<string, string>

i18n.use(initReactI18next).init({
  resources,
  lng: 'en-US',
  supportedLngs: supportedLanguages,
  fallbackLng: 'en-US',
  interpolation: {
    escapeValue: false, // not needed for react as it escapes by default
  },
  react: {
    useSuspense: false,
  },
})

export default i18n
