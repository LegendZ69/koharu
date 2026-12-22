'use client'

import { PreviewCard as PreviewCardPrimitive } from '@base-ui/react/preview-card'

import {
  usePopupContentRef,
  usePopupDismissRoot,
  usePopupTriggerRef,
} from '@koharu/ui/lib/popup-dismiss'
import { cn } from '@koharu/ui/lib/utils'

function HoverCard({ actionsRef: externalActionsRef, ...props }: PreviewCardPrimitive.Root.Props) {
  const { actionsRef, wrap } = usePopupDismissRoot({ actionsRef: externalActionsRef })
  return wrap(
    <PreviewCardPrimitive.Root data-slot='hover-card' actionsRef={actionsRef} {...props} />,
  )
}

function HoverCardTrigger({ ref, ...props }: PreviewCardPrimitive.Trigger.Props) {
  const mergedRef = usePopupTriggerRef(ref)
  return <PreviewCardPrimitive.Trigger ref={mergedRef} data-slot='hover-card-trigger' {...props} />
}

function HoverCardContent({
  ref,
  className,
  side = 'bottom',
  sideOffset = 4,
  align = 'center',
  alignOffset = 4,
  ...props
}: PreviewCardPrimitive.Popup.Props &
  Pick<PreviewCardPrimitive.Positioner.Props, 'align' | 'alignOffset' | 'side' | 'sideOffset'>) {
  const mergedRef = usePopupContentRef(ref)
  return (
    <PreviewCardPrimitive.Portal data-slot='hover-card-portal'>
      <PreviewCardPrimitive.Positioner
        align={align}
        alignOffset={alignOffset}
        side={side}
        sideOffset={sideOffset}
        className='isolate z-50'
      >
        <PreviewCardPrimitive.Popup
          ref={mergedRef}
          data-slot='hover-card-content'
          className={cn(
            'z-50 w-64 origin-(--transform-origin) rounded-lg bg-popover p-2.5 text-sm text-popover-foreground shadow-md ring-1 ring-foreground/10 outline-hidden duration-100 data-[side=bottom]:slide-in-from-top-2 data-[side=inline-end]:slide-in-from-left-2 data-[side=inline-start]:slide-in-from-right-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2 data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95',
            className,
          )}
          {...props}
        />
      </PreviewCardPrimitive.Positioner>
    </PreviewCardPrimitive.Portal>
  )
}

export { HoverCard, HoverCardTrigger, HoverCardContent }
