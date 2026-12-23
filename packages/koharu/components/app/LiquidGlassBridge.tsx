'use client'

import { useTheme } from 'next-themes'
import { useEffect, useLayoutEffect, useRef } from 'react'

import { refresh, systemGlassKey, useSystemGlass } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands, type GlassAppearance, type GlassRegion } from '@koharu/ipc/protocol'

const GLASS_SURFACE_SELECTOR = [
  '[data-liquid-glass="surface"]',
  '[data-slot="popover-content"]',
  '[data-slot="dropdown-menu-content"]',
  '[data-slot="dropdown-menu-sub-content"]',
  '[data-slot="menubar-content"]',
  '[data-slot="menubar-sub-content"]',
  '[data-slot="context-menu-content"]',
  '[data-slot="context-menu-sub-content"]',
  '[data-slot="select-content"]',
  '[data-slot="dialog-content"]',
  '[data-slot="alert-dialog-content"]',
  '[data-slot="toast"]',
].join(', ')

const DYNAMIC_GLASS_PROPERTIES = [
  '--card',
  '--popover',
  '--secondary',
  '--muted',
  '--accent',
  '--border',
  '--input',
  '--surface-titlebar',
  '--surface-sidebar',
  '--surface-toolbar',
  '--surface-panel',
  '--surface-floating',
  '--surface-well',
  '--surface-sheet',
  '--surface-ruler',
  '--glass-border',
  '--glass-divider',
  '--glass-rim',
  '--glass-sheen',
  '--glass-backdrop',
  '--shadow-titlebar',
  '--shadow-panel',
  '--shadow-content',
  '--shadow-toolrail',
  '--shadow-floating',
] as const

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0.5
  return Math.min(1, Math.max(0, value))
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

function pct(a: number, b: number, t: number): string {
  return `${Math.round(lerp(a, b, t))}%`
}

function clearDynamicGlassTokens(root: HTMLElement): void {
  for (const prop of DYNAMIC_GLASS_PROPERTIES) {
    root.style.removeProperty(prop)
  }
}

/** Applies continuous Liquid Glass CSS variables interpolated across `tint` in `[0, 1]`
 * (`0` = ultra-clear glass, `0.5` = macOS default balanced tint, `1` = heavily frosted tint). */
function applyDynamicGlassTokens(
  root: HTMLElement,
  tone: 'light' | 'dark' | 'oled',
  tint: number,
): void {
  const t = clamp01(tint)
  const blur = Math.round(lerp(10, 32, t))
  const sat = Math.round(lerp(150, 195, t))

  if (tone === 'light') {
    const bright = lerp(1.01, 1.04, t).toFixed(2)
    root.style.setProperty('--card', `rgb(255 255 255 / ${pct(28, 82, t)})`)
    root.style.setProperty('--popover', `rgb(255 255 255 / ${pct(52, 92, t)})`)
    root.style.setProperty('--secondary', `rgb(255 255 255 / ${pct(22, 68, t)})`)
    root.style.setProperty('--muted', `rgb(255 255 255 / ${pct(20, 64, t)})`)
    root.style.setProperty('--accent', `rgb(216 91 106 / ${pct(19, 14, t)})`)
    root.style.setProperty('--border', `rgb(17 17 17 / ${pct(14, 11, t)})`)
    root.style.setProperty('--input', `rgb(17 17 17 / ${pct(19, 15, t)})`)
    root.style.setProperty('--surface-titlebar', `rgb(255 247 249 / ${pct(14, 72, t)})`)
    root.style.setProperty('--surface-sidebar', 'var(--surface-titlebar)')
    root.style.setProperty('--surface-toolbar', `rgb(255 255 255 / ${pct(26, 80, t)})`)
    root.style.setProperty('--surface-panel', `rgb(255 255 255 / ${pct(24, 78, t)})`)
    root.style.setProperty('--surface-floating', `rgb(255 255 255 / ${pct(48, 90, t)})`)
    root.style.setProperty('--surface-well', `rgb(255 255 255 / ${pct(22, 68, t)})`)
    root.style.setProperty('--surface-sheet', `rgb(255 255 255 / ${pct(14, 72, t)})`)
    root.style.setProperty('--surface-ruler', `rgb(255 255 255 / ${pct(66, 92, t)})`)
    root.style.setProperty('--glass-border', `rgb(255 255 255 / ${pct(82, 58, t)})`)
    root.style.setProperty('--glass-divider', `rgb(17 17 17 / ${pct(12, 9, t)})`)
    root.style.setProperty(
      '--glass-rim',
      `inset 0 1px 0 0 rgb(255 255 255 / ${pct(96, 78, t)}), inset 0 0 0 0.5px rgb(255 255 255 / ${pct(72, 46, t)}), inset 0 -1px 0 0 rgb(17 17 17 / ${pct(9, 5, t)})`,
    )
    root.style.setProperty(
      '--glass-sheen',
      `linear-gradient(165deg, rgb(255 255 255 / ${pct(58, 34, t)}) 0%, rgb(255 255 255 / ${pct(5, 12, t)}) 42%, rgb(255 255 255 / ${pct(26, 16, t)}) 100%)`,
    )
    root.style.setProperty(
      '--glass-backdrop',
      `blur(${blur}px) saturate(${sat}%) brightness(${bright})`,
    )
    root.style.setProperty(
      '--shadow-titlebar',
      `0 1px 0 rgb(255 255 255 / ${pct(64, 48, t)}), 0 4px 16px rgb(125 45 59 / 0.06)`,
    )
    root.style.setProperty(
      '--shadow-panel',
      'var(--glass-rim), 0 8px 28px rgb(17 17 17 / 0.09), 0 1px 3px rgb(17 17 17 / 0.06)',
    )
    root.style.setProperty(
      '--shadow-content',
      `inset 1px 1px 0 rgb(255 255 255 / ${pct(76, 56, t)}), -1px -1px 12px rgb(17 17 17 / 0.06)`,
    )
    root.style.setProperty(
      '--shadow-toolrail',
      'var(--glass-rim), 0 10px 28px rgb(17 17 17 / 0.14), 0 2px 6px rgb(17 17 17 / 0.08)',
    )
    root.style.setProperty(
      '--shadow-floating',
      'var(--glass-rim), 0 16px 40px rgb(17 17 17 / 0.18), 0 3px 10px rgb(17 17 17 / 0.09)',
    )
    return
  }

  if (tone === 'oled') {
    const bright = lerp(1.01, 1.05, t).toFixed(2)
    root.style.setProperty('--card', `rgb(0 0 0 / ${pct(32, 86, t)})`)
    root.style.setProperty('--popover', `rgb(8 8 11 / ${pct(64, 94, t)})`)
    root.style.setProperty('--secondary', `rgb(255 255 255 / ${pct(5, 9, t)})`)
    root.style.setProperty('--muted', `rgb(255 255 255 / ${pct(4, 8, t)})`)
    root.style.setProperty('--accent', `rgb(240 123 137 / ${pct(25, 20, t)})`)
    root.style.setProperty('--border', `rgb(255 255 255 / ${pct(18, 12, t)})`)
    root.style.setProperty('--input', `rgb(255 255 255 / ${pct(22, 16, t)})`)
    root.style.setProperty('--surface-titlebar', `rgb(0 0 0 / ${pct(16, 78, t)})`)
    root.style.setProperty('--surface-sidebar', 'var(--surface-titlebar)')
    root.style.setProperty('--surface-toolbar', `rgb(0 0 0 / ${pct(30, 86, t)})`)
    root.style.setProperty('--surface-panel', `rgb(0 0 0 / ${pct(28, 84, t)})`)
    root.style.setProperty('--surface-floating', `rgb(8 8 11 / ${pct(60, 92, t)})`)
    root.style.setProperty('--surface-well', `rgb(255 255 255 / ${pct(4, 8, t)})`)
    root.style.setProperty('--surface-sheet', `rgb(0 0 0 / ${pct(16, 76, t)})`)
    root.style.setProperty('--surface-ruler', `rgb(0 0 0 / ${pct(68, 94, t)})`)
    root.style.setProperty('--glass-border', `rgb(255 255 255 / ${pct(32, 18, t)})`)
    root.style.setProperty('--glass-divider', `rgb(255 255 255 / ${pct(13, 9, t)})`)
    root.style.setProperty(
      '--glass-rim',
      `inset 0 1px 0 0 rgb(255 255 255 / ${pct(38, 20, t)}), inset 0 0 0 0.5px rgb(255 255 255 / ${pct(18, 10, t)}), inset 0 -1px 0 0 rgb(0 0 0 / 50%)`,
    )
    root.style.setProperty(
      '--glass-sheen',
      `linear-gradient(165deg, rgb(255 255 255 / ${pct(18, 8, t)}) 0%, rgb(255 255 255 / 1%) 42%, rgb(255 255 255 / ${pct(8, 3, t)}) 100%)`,
    )
    root.style.setProperty(
      '--glass-backdrop',
      `blur(${blur}px) saturate(${sat}%) brightness(${bright})`,
    )
    root.style.setProperty('--shadow-titlebar', `0 1px 0 rgb(255 255 255 / ${pct(13, 9, t)})`)
    root.style.setProperty('--shadow-panel', 'var(--glass-rim), 0 10px 30px rgb(0 0 0 / 0.62)')
    root.style.setProperty(
      '--shadow-content',
      `inset 1px 1px 0 rgb(255 255 255 / ${pct(20, 12, t)}), -1px -1px 12px rgb(0 0 0 / 0.5)`,
    )
    root.style.setProperty('--shadow-toolrail', 'var(--glass-rim), 0 12px 32px rgb(0 0 0 / 0.68)')
    root.style.setProperty('--shadow-floating', 'var(--glass-rim), 0 18px 46px rgb(0 0 0 / 0.78)')
    return
  }

  // Dark theme
  const bright = lerp(1.03, 1.07, t).toFixed(2)
  root.style.setProperty('--card', `rgb(18 18 22 / ${pct(30, 84, t)})`)
  root.style.setProperty('--popover', `rgb(22 22 26 / ${pct(58, 92, t)})`)
  root.style.setProperty('--secondary', `rgb(255 255 255 / ${pct(7, 11, t)})`)
  root.style.setProperty('--muted', `rgb(255 255 255 / ${pct(6, 10, t)})`)
  root.style.setProperty('--accent', `rgb(240 123 137 / ${pct(25, 20, t)})`)
  root.style.setProperty('--border', `rgb(255 255 255 / ${pct(18, 12, t)})`)
  root.style.setProperty('--input', `rgb(255 255 255 / ${pct(22, 16, t)})`)
  root.style.setProperty('--surface-titlebar', `rgb(18 13 16 / ${pct(16, 74, t)})`)
  root.style.setProperty('--surface-sidebar', 'var(--surface-titlebar)')
  root.style.setProperty('--surface-toolbar', `rgb(14 14 17 / ${pct(28, 82, t)})`)
  root.style.setProperty('--surface-panel', `rgb(16 16 20 / ${pct(26, 80, t)})`)
  root.style.setProperty('--surface-floating', `rgb(20 20 26 / ${pct(54, 90, t)})`)
  root.style.setProperty('--surface-well', `rgb(255 255 255 / ${pct(6, 10, t)})`)
  root.style.setProperty('--surface-sheet', `rgb(12 12 15 / ${pct(14, 72, t)})`)
  root.style.setProperty('--surface-ruler', `rgb(14 14 17 / ${pct(66, 92, t)})`)
  root.style.setProperty('--glass-border', `rgb(255 255 255 / ${pct(30, 16, t)})`)
  root.style.setProperty('--glass-divider', `rgb(255 255 255 / ${pct(13, 9, t)})`)
  root.style.setProperty(
    '--glass-rim',
    `inset 0 1px 0 0 rgb(255 255 255 / ${pct(36, 18, t)}), inset 0 0 0 0.5px rgb(255 255 255 / ${pct(17, 9, t)}), inset 0 -1px 0 0 rgb(0 0 0 / 32%)`,
  )
  root.style.setProperty(
    '--glass-sheen',
    `linear-gradient(165deg, rgb(255 255 255 / ${pct(18, 8, t)}) 0%, rgb(255 255 255 / 2%) 42%, rgb(255 255 255 / ${pct(9, 4, t)}) 100%)`,
  )
  root.style.setProperty(
    '--glass-backdrop',
    `blur(${blur}px) saturate(${sat}%) brightness(${bright})`,
  )
  root.style.setProperty(
    '--shadow-titlebar',
    `0 1px 0 rgb(255 255 255 / ${pct(13, 9, t)}), 0 4px 16px rgb(0 0 0 / 0.28)`,
  )
  root.style.setProperty(
    '--shadow-panel',
    'var(--glass-rim), 0 10px 30px rgb(0 0 0 / 0.44), 0 1px 3px rgb(0 0 0 / 0.32)',
  )
  root.style.setProperty(
    '--shadow-content',
    `inset 1px 1px 0 rgb(255 255 255 / ${pct(20, 11, t)}), -1px -1px 14px rgb(0 0 0 / 0.34)`,
  )
  root.style.setProperty(
    '--shadow-toolrail',
    'var(--glass-rim), 0 12px 30px rgb(0 0 0 / 0.48), 0 2px 8px rgb(0 0 0 / 0.32)',
  )
  root.style.setProperty(
    '--shadow-floating',
    'var(--glass-rim), 0 18px 44px rgb(0 0 0 / 0.58), 0 3px 10px rgb(0 0 0 / 0.38)',
  )
}

function visibleCornerRadius(element: Element): number | null {
  const style = getComputedStyle(element)
  if (
    style.display === 'none' ||
    style.visibility === 'hidden' ||
    Number.parseFloat(style.opacity) <= 0.01
  ) {
    return null
  }
  let parent = element.parentElement
  for (let depth = 0; depth < 3 && parent; depth += 1) {
    const parentStyle = getComputedStyle(parent)
    if (
      parentStyle.display === 'none' ||
      parentStyle.visibility === 'hidden' ||
      Number.parseFloat(parentStyle.opacity) <= 0.01
    ) {
      return null
    }
    parent = parent.parentElement
  }
  return Number.parseFloat(style.borderTopLeftRadius) || 12
}

function roundHalf(value: number): number {
  return Math.round(value * 2) / 2
}

function measureGlassRegions(nodes: Iterable<Element>): GlassRegion[] {
  const regions: GlassRegion[] = []
  for (const node of nodes) {
    const radius = visibleCornerRadius(node)
    if (radius === null) continue
    const rect = node.getBoundingClientRect()
    if (rect.width < 2 || rect.height < 2) continue
    regions.push({
      x: roundHalf(rect.left),
      y: roundHalf(rect.top),
      width: roundHalf(rect.width),
      height: roundHalf(rect.height),
      radius: roundHalf(radius),
    })
  }
  return regions
}

function sameRegions(a: readonly GlassRegion[], b: readonly GlassRegion[]): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i += 1) {
    if (
      a[i].x !== b[i].x ||
      a[i].y !== b[i].y ||
      a[i].width !== b[i].width ||
      a[i].height !== b[i].height ||
      a[i].radius !== b[i].radius
    ) {
      return false
    }
  }
  return true
}

/** Syncs the Liquid Glass setting (Off, System, Regular, Clear, Custom slider)
 * with CSS tokens, the native macOS `NSGlassEffectView` backdrop & window
 * appearance, and the wgpu compositor's over-canvas glass refraction regions. */
export function LiquidGlassBridge() {
  const liquidGlass = useKoharuStore((state) => state.liquidGlass)
  const liquidGlassTint = useKoharuStore((state) => state.liquidGlassTint)
  const systemGlass = useSystemGlass().data
  const { theme, resolvedTheme } = useTheme()
  const lastRegionsRef = useRef<GlassRegion[]>([])

  const systemDisabled = liquidGlass === 'system' && Boolean(systemGlass?.reduce_transparency)
  const glassEnabled = liquidGlass !== 'off' && !systemDisabled
  const effectiveTint =
    liquidGlass === 'custom'
      ? clamp01(liquidGlassTint)
      : liquidGlass === 'system'
        ? clamp01(systemGlass?.tint_amount ?? 0.5)
        : liquidGlass === 'clear'
          ? 0.2
          : 0.58

  // Re-read macOS System Settings Liquid Glass / Reduce Transparency on focus.
  useEffect(() => {
    const onFocus = () => {
      if (useKoharuStore.getState().liquidGlass === 'system') {
        void refresh(systemGlassKey)
      }
    }
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [])

  useLayoutEffect(() => {
    const root = document.documentElement
    const isOled = theme === 'oled' || root.classList.contains('oled')
    const isDark =
      !isOled && (resolvedTheme === 'dark' || theme === 'dark' || root.classList.contains('dark'))
    const tone: 'light' | 'dark' | 'oled' = isOled ? 'oled' : isDark ? 'dark' : 'light'

    if (!glassEnabled) {
      root.dataset.glass = 'off'
      delete root.dataset.glassActive
      delete root.dataset.glassClear
      clearDynamicGlassTokens(root)
      return
    }

    root.dataset.glass = liquidGlass
    root.dataset.glassActive = 'true'
    root.dataset.glassClear = effectiveTint < 0.35 ? 'true' : 'false'

    if (liquidGlass === 'system' || liquidGlass === 'custom') {
      applyDynamicGlassTokens(root, tone, effectiveTint)
    } else {
      clearDynamicGlassTokens(root)
    }
  }, [liquidGlass, glassEnabled, effectiveTint, theme, resolvedTheme])

  useEffect(() => {
    const appearance: GlassAppearance =
      theme === 'light' ? 'light' : theme === 'dark' || theme === 'oled' ? 'dark' : 'system'
    const dark =
      resolvedTheme === 'dark' ||
      resolvedTheme === 'oled' ||
      document.documentElement.classList.contains('dark') ||
      document.documentElement.classList.contains('oled')
    void commands
      .setWindowGlass(liquidGlass, effectiveTint, appearance, dark)
      .catch(() => undefined)
  }, [liquidGlass, effectiveTint, systemGlass, theme, resolvedTheme])

  useEffect(() => {
    const syncRegions = (next: GlassRegion[]) => {
      if (sameRegions(lastRegionsRef.current, next)) return
      lastRegionsRef.current = next
      void commands.setGlassRegions(next).catch(() => undefined)
    }

    if (!glassEnabled) {
      syncRegions([])
      return
    }

    let raf = 0
    const observed = new Set<Element>()
    const resizeObserver = new ResizeObserver(() => schedule())

    const refreshObserved = (): Element[] => {
      const nodes = Array.from(document.querySelectorAll(GLASS_SURFACE_SELECTOR))
      const current = new Set(nodes)
      for (const element of observed) {
        if (!current.has(element)) {
          resizeObserver.unobserve(element)
          observed.delete(element)
        }
      }
      for (const element of nodes) {
        if (!observed.has(element)) {
          resizeObserver.observe(element)
          observed.add(element)
        }
      }
      return nodes
    }

    const flush = () => {
      raf = 0
      const nodes = refreshObserved()
      syncRegions(measureGlassRegions(nodes))
    }

    const schedule = () => {
      if (raf === 0) raf = window.requestAnimationFrame(flush)
    }

    const affectsGlassSurface = (records: MutationRecord[]): boolean => {
      for (const record of records) {
        if (record.type === 'attributes') {
          const target = record.target
          if (!(target instanceof Element)) continue
          if (observed.has(target) || target.matches(GLASS_SURFACE_SELECTOR)) return true
          for (const element of observed) {
            if (target.contains(element)) return true
          }
          continue
        }
        for (const list of [record.addedNodes, record.removedNodes]) {
          for (const node of list) {
            if (!(node instanceof Element)) continue
            if (
              observed.has(node) ||
              node.matches(GLASS_SURFACE_SELECTOR) ||
              node.querySelector(GLASS_SURFACE_SELECTOR) !== null
            ) {
              return true
            }
          }
        }
      }
      return false
    }

    flush()

    const mutationObserver = new MutationObserver((records) => {
      if (affectsGlassSurface(records)) schedule()
    })
    mutationObserver.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: [
        'style',
        'class',
        'data-liquid-glass',
        'data-state',
        'data-open',
        'data-visible',
        'hidden',
      ],
    })
    window.addEventListener('resize', schedule)

    return () => {
      if (raf !== 0) window.cancelAnimationFrame(raf)
      mutationObserver.disconnect()
      resizeObserver.disconnect()
      window.removeEventListener('resize', schedule)
    }
  }, [glassEnabled])

  return null
}
