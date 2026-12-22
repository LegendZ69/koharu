'use client'

import * as React from 'react'

export const DISMISS_POPUPS_EVENT = 'koharu:dismiss-popups'

export interface PopupActions {
  close: () => void
  unmount?: () => void
}

interface PopupEntry {
  id: number
  parentId: number | null
  close: () => void
  getContentEl: () => HTMLElement | null
  getTriggerEls: () => Set<HTMLElement>
  exemptTrigger: boolean
  allowMenubarSwitch: boolean
  dismissOnWindowBlur: boolean
}

interface PopupDismissContextValue {
  id: number
  setContentEl: (el: HTMLElement | null) => void
  addTriggerEl: (el: HTMLElement) => void
  removeTriggerEl: (el: HTMLElement) => void
}

const PopupDismissContext = React.createContext<PopupDismissContextValue | null>(null)

let nextPopupId = 1
const entries = new Map<number, PopupEntry>()
let listenersAttached = false

function isEntryOpen(entry: PopupEntry): boolean {
  const content = entry.getContentEl()
  return (
    content !== null &&
    content.isConnected &&
    content.hasAttribute('data-open') &&
    !content.hasAttribute('data-closed') &&
    !content.hidden
  )
}

function isTargetInsideEntry(
  entry: PopupEntry,
  target: Node | null,
  isPrimaryButton: boolean,
): boolean {
  if (!target) return false
  const content = entry.getContentEl()
  if (content && content.contains(target)) {
    return true
  }
  if (!isPrimaryButton) {
    return false
  }
  const triggers = entry.getTriggerEls()
  if (entry.exemptTrigger) {
    for (const trigger of triggers) {
      if (trigger.isConnected && trigger.contains(target)) {
        return true
      }
    }
  }
  if (entry.allowMenubarSwitch && target instanceof Element) {
    const clickedMenubarTrigger = target.closest('[data-slot="menubar-trigger"]')
    if (clickedMenubarTrigger) {
      for (const trigger of triggers) {
        const menubar = trigger.closest('[data-slot="menubar"]')
        if (menubar && menubar.contains(clickedMenubarTrigger)) {
          return true
        }
      }
    }
  }
  return false
}

function closeEntries(toClose: PopupEntry[]) {
  const ordered = [...toClose].sort((a, b) => b.id - a.id)
  for (const entry of ordered) {
    if (!isEntryOpen(entry)) continue
    try {
      entry.close()
    } catch {
      // Ignore actions for popups that unmounted mid-dismissal.
    }
  }
}

function handlePointerDown(event: PointerEvent) {
  if (entries.size === 0) return
  const openEntries: PopupEntry[] = []
  for (const entry of entries.values()) {
    if (isEntryOpen(entry)) {
      openEntries.push(entry)
    }
  }
  if (openEntries.length === 0) return

  const target = event.target instanceof Node ? event.target : null
  const isPrimaryButton = event.button === 0
  const keepIds = new Set<number>()

  for (const entry of openEntries) {
    if (isTargetInsideEntry(entry, target, isPrimaryButton)) {
      let current: PopupEntry | undefined = entry
      while (current) {
        if (keepIds.has(current.id)) break
        keepIds.add(current.id)
        current = current.parentId !== null ? entries.get(current.parentId) : undefined
      }
    }
  }

  const toClose = openEntries.filter((entry) => !keepIds.has(entry.id))
  if (toClose.length > 0) {
    closeEntries(toClose)
  }
}

function handleDismissAll() {
  const openEntries: PopupEntry[] = []
  for (const entry of entries.values()) {
    if (isEntryOpen(entry)) {
      openEntries.push(entry)
    }
  }
  if (openEntries.length > 0) {
    closeEntries(openEntries)
  }
}

function handleWindowBlur() {
  const openEntries: PopupEntry[] = []
  for (const entry of entries.values()) {
    if (entry.dismissOnWindowBlur && isEntryOpen(entry)) {
      openEntries.push(entry)
    }
  }
  if (openEntries.length > 0) {
    closeEntries(openEntries)
  }
}

function attachGlobalListeners() {
  if (listenersAttached || typeof document === 'undefined' || typeof window === 'undefined') return
  listenersAttached = true
  document.addEventListener('pointerdown', handlePointerDown, true)
  window.addEventListener(DISMISS_POPUPS_EVENT, handleDismissAll)
  window.addEventListener('blur', handleWindowBlur)
}

function detachGlobalListenersIfEmpty() {
  if (!listenersAttached || entries.size > 0) return
  listenersAttached = false
  if (typeof document !== 'undefined') {
    document.removeEventListener('pointerdown', handlePointerDown, true)
  }
  if (typeof window !== 'undefined') {
    window.removeEventListener(DISMISS_POPUPS_EVENT, handleDismissAll)
    window.removeEventListener('blur', handleWindowBlur)
  }
}

export function dismissAllPopups() {
  handleDismissAll()
}

export function mergeRefs<T>(
  ...refs: Array<React.Ref<T> | undefined | null>
): React.RefCallback<T> {
  return (node: T | null) => {
    for (const ref of refs) {
      if (!ref) continue
      if (typeof ref === 'function') {
        ref(node)
      } else {
        ;(ref as React.MutableRefObject<T | null>).current = node
      }
    }
  }
}

export interface UsePopupDismissRootOptions<T extends PopupActions> {
  actionsRef?: React.RefObject<T | null> | null
  exemptTrigger?: boolean
  allowMenubarSwitch?: boolean
  dismissOnWindowBlur?: boolean
}

export function usePopupDismissRoot<T extends PopupActions>({
  actionsRef: externalActionsRef,
  exemptTrigger = true,
  allowMenubarSwitch = false,
  dismissOnWindowBlur = true,
}: UsePopupDismissRootOptions<T> = {}) {
  const parent = React.useContext(PopupDismissContext)
  const idRef = React.useRef<number | null>(null)
  if (idRef.current === null) {
    idRef.current = nextPopupId++
  }
  const id = idRef.current

  const internalActionsRef = React.useRef<T | null>(null)
  const externalActionsHolder = React.useRef(externalActionsRef)
  externalActionsHolder.current = externalActionsRef

  const actionsRef = React.useMemo<React.RefObject<T | null>>(
    () => ({
      get current() {
        return internalActionsRef.current
      },
      set current(value: T | null) {
        internalActionsRef.current = value
        if (externalActionsHolder.current) {
          externalActionsHolder.current.current = value
        }
      },
    }),
    [],
  )

  const contentElRef = React.useRef<HTMLElement | null>(null)
  const triggerElsRef = React.useRef<Set<HTMLElement>>(new Set())

  const optionsRef = React.useRef({
    parentId: parent?.id ?? null,
    exemptTrigger,
    allowMenubarSwitch,
    dismissOnWindowBlur,
  })
  optionsRef.current = {
    parentId: parent?.id ?? null,
    exemptTrigger,
    allowMenubarSwitch,
    dismissOnWindowBlur,
  }

  React.useEffect(() => {
    const entry: PopupEntry = {
      id,
      get parentId() {
        return optionsRef.current.parentId
      },
      close: () => {
        internalActionsRef.current?.close()
      },
      getContentEl: () => contentElRef.current,
      getTriggerEls: () => triggerElsRef.current,
      get exemptTrigger() {
        return optionsRef.current.exemptTrigger
      },
      get allowMenubarSwitch() {
        return optionsRef.current.allowMenubarSwitch
      },
      get dismissOnWindowBlur() {
        return optionsRef.current.dismissOnWindowBlur
      },
    }
    entries.set(id, entry)
    attachGlobalListeners()
    return () => {
      entries.delete(id)
      detachGlobalListenersIfEmpty()
    }
  }, [id])

  const contextValue = React.useMemo<PopupDismissContextValue>(
    () => ({
      id,
      setContentEl: (el: HTMLElement | null) => {
        contentElRef.current = el
      },
      addTriggerEl: (el: HTMLElement) => {
        triggerElsRef.current.add(el)
      },
      removeTriggerEl: (el: HTMLElement) => {
        triggerElsRef.current.delete(el)
      },
    }),
    [id],
  )

  const wrap = React.useCallback(
    (children: React.ReactNode) =>
      React.createElement(PopupDismissContext.Provider, { value: contextValue }, children),
    [contextValue],
  )

  return { actionsRef, wrap }
}

export function usePopupContentRef<T extends HTMLElement = HTMLElement>(
  externalRef?: React.Ref<T> | null,
): React.RefCallback<T> {
  const ctx = React.useContext(PopupDismissContext)
  const registerContent = React.useCallback(
    (node: T | null) => {
      ctx?.setContentEl(node)
    },
    [ctx],
  )
  return React.useMemo(
    () => mergeRefs(externalRef, registerContent),
    [externalRef, registerContent],
  )
}

export function usePopupTriggerRef<T extends HTMLElement = HTMLElement>(
  externalRef?: React.Ref<T> | null,
): React.RefCallback<T> {
  const ctx = React.useContext(PopupDismissContext)
  const prevNodeRef = React.useRef<HTMLElement | null>(null)
  const registerTrigger = React.useCallback(
    (node: T | null) => {
      if (prevNodeRef.current && prevNodeRef.current !== node) {
        ctx?.removeTriggerEl(prevNodeRef.current)
      }
      prevNodeRef.current = node
      if (node) {
        ctx?.addTriggerEl(node)
      }
    },
    [ctx],
  )
  return React.useMemo(
    () => mergeRefs(externalRef, registerTrigger),
    [externalRef, registerTrigger],
  )
}
