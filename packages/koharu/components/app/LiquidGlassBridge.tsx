'use client'

import { useTheme } from 'next-themes'
import { useEffect, useLayoutEffect, useRef } from 'react'

import {
  DEFAULT_SYSTEM_GLASS,
  displayHdrKey,
  queryClient,
  refresh,
  systemGlassKey,
  useSystemGlass,
} from '@/lib/queries'
import { DEFAULT_LIQUID_GLASS, useKoharuStore } from '@/lib/store'
import {
  commands,
  type GlassAppearance,
  type GlassLayer,
  type GlassRegion,
  type GlassStyle,
  type GlassTone,
} from '@koharu/ipc/protocol'

const OVERLAY_SLOTS = new Set([
  'popover-content',
  'dropdown-menu-content',
  'dropdown-menu-sub-content',
  'menubar-content',
  'menubar-sub-content',
  'context-menu-content',
  'context-menu-sub-content',
  'select-content',
  'dialog-content',
  'alert-dialog-content',
  'toast',
])

const GLASS_SURFACE_SELECTOR = [
  '[data-liquid-glass="chrome"]',
  '[data-liquid-glass="control"]',
  '[data-liquid-glass="surface"]',
  ...[...OVERLAY_SLOTS].map((slot) => `[data-slot="${slot}"]`),
].join(', ')

function normalizeGlassStyle(style: GlassStyle | string): GlassStyle {
  return style === 'off' || style === 'regular' || style === 'clear' ? style : DEFAULT_LIQUID_GLASS
}

function visibleCornerRadius(element: Element): number | null {
  const hasCheckVisibility = typeof element.checkVisibility === 'function'
  if (
    hasCheckVisibility &&
    !element.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })
  ) {
    return null
  }
  const style = getComputedStyle(element)
  if (
    style.display === 'none' ||
    style.visibility === 'hidden' ||
    Number.parseFloat(style.opacity) <= 0.01
  ) {
    return null
  }
  if (!hasCheckVisibility) {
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
  }
  const parsed = Number.parseFloat(style.borderTopLeftRadius)
  return Number.isFinite(parsed) ? parsed : 12
}

function roundHalf(value: number): number {
  return Math.round(value * 2) / 2
}

function regionRole(element: Element): {
  layer: GlassLayer
  interactive: boolean
  force_regular: boolean
} {
  const slot = element.getAttribute('data-slot')
  if (slot && OVERLAY_SLOTS.has(slot)) {
    return { layer: 'overlay', interactive: false, force_regular: false }
  }
  const kind = element.getAttribute('data-liquid-glass')
  if (kind === 'chrome') {
    // Structural sidebars & inspectors stay `Regular` per Apple HIG.
    return { layer: 'chrome', interactive: false, force_regular: true }
  }
  if (kind === 'control') {
    // Floating interactive controls opt into macOS 27.0+ `effectIsInteractive`.
    return { layer: 'chrome', interactive: true, force_regular: false }
  }
  if (kind === 'surface') {
    // Floating panels (`ActivityCenter`, `HistoryWindow`, borderless `TitleBar`)
    // sit in Layer 1B (`overlay`) above workspace chrome.
    return { layer: 'overlay', interactive: false, force_regular: false }
  }
  return { layer: 'chrome', interactive: false, force_regular: false }
}

function measureGlassRegions(nodes: Iterable<Element>): GlassRegion[] {
  const regions: GlassRegion[] = []
  for (const node of nodes) {
    const rect = node.getBoundingClientRect()
    if (rect.width < 2 || rect.height < 2) continue
    const rawRadius = visibleCornerRadius(node)
    if (rawRadius === null) continue
    const maxRadius = Math.min(rect.width, rect.height) * 0.5
    const radius = Math.min(Math.max(rawRadius, 0), maxRadius)
    const role = regionRole(node)
    regions.push({
      x: roundHalf(rect.left),
      y: roundHalf(rect.top),
      width: roundHalf(rect.width),
      height: roundHalf(rect.height),
      radius: roundHalf(radius),
      layer: role.layer,
      interactive: role.interactive,
      force_regular: role.force_regular,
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
      a[i].radius !== b[i].radius ||
      a[i].layer !== b[i].layer ||
      a[i].interactive !== b[i].interactive ||
      a[i].force_regular !== b[i].force_regular
    ) {
      return false
    }
  }
  return true
}

/** Synchronizes Liquid Glass (`Off` / `Regular` / `Clear`), OS window appearance,
 * public macOS Accessibility display flags, native concentric outer corner radius,
 * and pooled `NSGlassEffectView` surface regions with AppKit. */
export function LiquidGlassBridge() {
  const rawGlass = useKoharuStore((state) => state.liquidGlass)
  const liquidGlass = normalizeGlassStyle(rawGlass)
  const systemGlass = useSystemGlass().data ?? DEFAULT_SYSTEM_GLASS
  const { theme, resolvedTheme } = useTheme()
  const lastRegionsRef = useRef<GlassRegion[]>([])

  const glassEnabled = liquidGlass !== 'off'
  const nativeGlassActive = glassEnabled && systemGlass.native_glass

  // Re-read OS accessibility & outer window corner radius on window focus.
  useEffect(() => {
    const onFocus = () => {
      void refresh(systemGlassKey)
    }
    window.addEventListener('focus', onFocus)
    return () => window.removeEventListener('focus', onFocus)
  }, [])

  useLayoutEffect(() => {
    const root = document.documentElement
    root.dataset.glass = liquidGlass
    root.dataset.nativeGlass = nativeGlassActive ? 'true' : 'false'
    root.dataset.reduceTransparency = systemGlass.reduce_transparency ? 'true' : 'false'
    root.dataset.increaseContrast = systemGlass.increase_contrast ? 'true' : 'false'
    const cornerRadius =
      Number.isFinite(systemGlass.window_corner_radius) && systemGlass.window_corner_radius >= 0
        ? systemGlass.window_corner_radius
        : 16
    root.style.setProperty('--window-corner-radius', `${cornerRadius}px`)
  }, [
    liquidGlass,
    nativeGlassActive,
    systemGlass.reduce_transparency,
    systemGlass.increase_contrast,
    systemGlass.window_corner_radius,
  ])

  useEffect(() => {
    const appearance: GlassAppearance =
      theme === 'light' ? 'light' : theme === 'dark' || theme === 'oled' ? 'dark' : 'system'
    const effectiveTheme = theme === 'system' ? resolvedTheme : theme
    const root = document.documentElement
    const tone: GlassTone =
      effectiveTheme === 'oled'
        ? 'oled'
        : effectiveTheme === 'dark'
          ? 'dark'
          : effectiveTheme === 'light'
            ? 'light'
            : root.classList.contains('oled')
              ? 'oled'
              : root.classList.contains('dark')
                ? 'dark'
                : 'light'
    void commands.setWindowGlass(liquidGlass, appearance, tone).catch(() => undefined)
  }, [liquidGlass, theme, resolvedTheme])

  useEffect(() => {
    const syncRegions = (next: GlassRegion[]) => {
      if (sameRegions(lastRegionsRef.current, next)) return
      lastRegionsRef.current = next
      void commands.setGlassRegions(next).catch(() => undefined)
    }

    if (!nativeGlassActive) {
      syncRegions([])
      return
    }

    let raf = 0
    const observed = new Set<Element>()
    const resizeObserver = new ResizeObserver(() => schedule())
    resizeObserver.observe(document.documentElement)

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
          // Only walk ancestors for visibility/layout attributes, skipping routine
          // style/class updates on unrelated leaf nodes (progress bars, badges, etc.).
          if (target.childElementCount > 0) {
            for (const element of observed) {
              if (target.contains(element)) return true
            }
          }
          continue
        }
        for (const list of [record.addedNodes, record.removedNodes]) {
          for (const node of list) {
            if (!(node instanceof Element)) continue
            if (observed.has(node) || node.matches(GLASS_SURFACE_SELECTOR)) {
              return true
            }
            if (node.childElementCount > 0 && node.querySelector(GLASS_SURFACE_SELECTOR) !== null) {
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
  }, [nativeGlassActive])

  const hdrEnabled = useKoharuStore((state) => state.hdrEnabled)
  useEffect(() => {
    void commands
      .setHdrEnabled(hdrEnabled)
      .then((info) => queryClient.setQueryData(displayHdrKey, info))
      .catch(() => undefined)
  }, [hdrEnabled])

  return null
}
