'use client'

import { InferenceControl } from '@/components/editor/InferenceControl'
import { send, usePage, useProject } from '@/lib/queries'
import {
  pipelineStages,
  untranslatedPageIds,
  useKoharuStore,
  type PipelineScope,
} from '@/lib/store'
import { commands, type Stage, type Target } from '@koharu/ipc/protocol'

export function CanvasCommandBar() {
  const project = useProject().data
  const page = usePage().data
  const selectedPages = useKoharuStore((state) => state.selectedPages)
  const processingStages = useKoharuStore((state) => state.processingStages)
  const pages = project?.pages ?? []
  const untranslated = untranslatedPageIds(pages, processingStages)

  const run = (selection: PipelineScope, stages: Stage[]) => {
    const ordered = pipelineStages.filter((stage) => stages.includes(stage))
    let target: Target
    if (selection === 'project') {
      target = 'project'
    } else if (selection === 'untranslated-pages') {
      const pending = untranslatedPageIds(pages, ordered)
      if (pending.length === 0) return
      target = { pages: pending }
    } else {
      const orderedSelected = pages
        .map((entry) => entry.id)
        .filter((id) => selectedPages.includes(id))
      if (orderedSelected.length === 0) return
      target = { pages: orderedSelected }
    }
    send(commands.runPipeline, target, ordered, true)
  }

  return (
    <header className='flex h-10 shrink-0 items-center gap-2 border-b border-border/60 bg-[var(--surface-toolbar)] px-2.5'>
      <div className='min-w-0 flex-1' />
      <InferenceControl disabled={!page} untranslatedCount={untranslated.length} onRun={run} />
    </header>
  )
}
