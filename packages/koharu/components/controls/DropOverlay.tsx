'use client'

import { getCurrentWindow } from '@tauri-apps/api/window'
import { Upload } from 'lucide-react'
import { useEffect, useEffectEvent, useState } from 'react'

/** Listens to native window drag-and-drop events (which work with off-screen CEF rendering)
 * and tracks hover state + dropped file/folder paths. */
export function useFileDrop(onDrop: (paths: string[]) => void, enabled = true) {
  const [dragging, setDragging] = useState(false)
  const [count, setCount] = useState(0)
  const handleDrop = useEffectEvent(onDrop)

  useEffect(() => {
    if (!enabled) {
      setDragging(false)
      setCount(0)
      return
    }
    let mounted = true
    const unlisten = getCurrentWindow().onDragDropEvent(({ payload }) => {
      if (!mounted) return
      if (payload.type === 'enter') {
        setDragging(true)
        setCount(payload.paths.length)
      } else if (payload.type === 'over') {
        setDragging(true)
      } else if (payload.type === 'leave') {
        setDragging(false)
        setCount(0)
      } else if (payload.type === 'drop') {
        setDragging(false)
        setCount(0)
        if (payload.paths.length > 0) handleDrop(payload.paths)
      }
    })
    return () => {
      mounted = false
      void unlisten.then((stop) => stop())
    }
  }, [enabled])

  return { dragging, count }
}

/** Translucent drag-and-drop target overlay displayed while files or folders hover over the window. */
export function DropOverlay({
  active,
  title,
  description,
}: {
  active: boolean
  title: string
  description: string
}) {
  if (!active) return null
  return (
    <div
      role='status'
      aria-live='polite'
      className='pointer-events-none absolute inset-0 z-50 flex items-center justify-center bg-background/75 p-6 backdrop-blur-xs'
    >
      <div className='flex max-w-sm flex-col items-center rounded-2xl border-2 border-dashed border-primary/70 bg-popover/95 px-8 py-7 text-center shadow-lg'>
        <span className='grid size-11 place-items-center rounded-xl bg-primary/12 text-primary'>
          <Upload className='size-5' />
        </span>
        <p className='mt-3 text-[13px] font-semibold text-foreground'>{title}</p>
        <p className='mt-1 text-[11px] leading-4 text-muted-foreground'>{description}</p>
      </div>
    </div>
  )
}
