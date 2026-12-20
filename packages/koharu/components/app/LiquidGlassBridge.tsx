'use client'

import { useTheme } from 'next-themes'
import { useEffect, useLayoutEffect, useRef } from 'react'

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

/** Syncs the Liquid Glass setting with CSS tokens (`data-glass`), the native
 * macOS `NSGlassEffectView` backdrop & window appearance, and the wgpu
 * compositor's over-canvas glass refraction regions. */
export function LiquidGlassBridge() {
  const liquidGlass = useKoharuStore((state) => state.liquidGlass)
  const { theme, resolvedTheme } = useTheme()
  const lastRegionsRef = useRef<GlassRegion[]>([])

  useLayoutEffect(() => {
    document.documentElement.dataset.glass = liquidGlass
  }, [liquidGlass])

  useEffect(() => {
    const appearance: GlassAppearance =
      theme === 'light' ? 'light' : theme === 'dark' || theme === 'oled' ? 'dark' : 'system'
    const dark =
      resolvedTheme === 'dark' ||
      resolvedTheme === 'oled' ||
      document.documentElement.classList.contains('dark') ||
      document.documentElement.classList.contains('oled')
    void commands.setWindowGlass(liquidGlass, appearance, dark).catch(() => undefined)
  }, [liquidGlass, theme, resolvedTheme])

  useEffect(() => {
    const syncRegions = (next: GlassRegion[]) => {
      if (sameRegions(lastRegionsRef.current, next)) return
      lastRegionsRef.current = next
      void commands.setGlassRegions(next).catch(() => undefined)
    }

    if (liquidGlass === 'off') {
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
  }, [liquidGlass])

  return null
}
