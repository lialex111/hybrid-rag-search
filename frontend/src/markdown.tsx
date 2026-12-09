import type { ReactNode } from 'react'

/**
 * A deliberately small Markdown renderer for streamed answers: fenced code,
 * headings, bullet/numbered lists, paragraphs, `inline code`, **bold**, *italic*, and
 * [chunk-id] citations. It builds React elements (never raw HTML), and it
 * tolerates half-finished input such as an unclosed code fence mid-stream.
 */

export type RenderCitation = (chunkId: string, key: string) => ReactNode

const INLINE_PATTERN = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*|\[[0-9a-f]{24}\])/g

function renderInline(text: string, renderCitation: RenderCitation, keyPrefix: string): ReactNode[] {
  return text.split(INLINE_PATTERN).map((part, index) => {
    const key = `${keyPrefix}-${index}`
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return <code key={key}>{part.slice(1, -1)}</code>
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={key}>{part.slice(2, -2)}</strong>
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return <em key={key}>{part.slice(1, -1)}</em>
    }
    if (/^\[[0-9a-f]{24}\]$/.test(part)) {
      return renderCitation(part.slice(1, -1), key)
    }
    return part
  })
}

function renderTextBlock(block: string, renderCitation: RenderCitation, key: string): ReactNode {
  const lines = block.split('\n').filter((line) => line.trim() !== '')
  if (lines.length === 0) {
    return null
  }

  const heading = /^(#{1,4})\s+(.*)$/.exec(lines[0])
  if (heading && lines.length === 1) {
    return <h3 key={key}>{renderInline(heading[2], renderCitation, key)}</h3>
  }

  const bullet = /^\s*[-*]\s+/
  const numbered = /^\s*\d+[.)]\s+/
  if (lines.every((line) => bullet.test(line))) {
    return (
      <ul key={key}>
        {lines.map((line, index) => (
          <li key={index}>{renderInline(line.replace(bullet, ''), renderCitation, `${key}-${index}`)}</li>
        ))}
      </ul>
    )
  }
  if (lines.every((line) => numbered.test(line))) {
    return (
      <ol key={key}>
        {lines.map((line, index) => (
          <li key={index}>{renderInline(line.replace(numbered, ''), renderCitation, `${key}-${index}`)}</li>
        ))}
      </ol>
    )
  }

  return (
    <p key={key}>
      {lines.flatMap((line, index) => [
        ...(index > 0 ? [<br key={`${key}-br-${index}`} />] : []),
        ...renderInline(line.replace(/^#{1,4}\s+/, ''), renderCitation, `${key}-${index}`),
      ])}
    </p>
  )
}

export function renderMarkdown(source: string, renderCitation: RenderCitation): ReactNode[] {
  const nodes: ReactNode[] = []
  const fence = /```([\w+-]*)\n?/g
  let cursor = 0
  let blockIndex = 0
  let match: RegExpExecArray | null

  const pushText = (text: string) => {
    for (const block of text.split(/\n{2,}/)) {
      const node = renderTextBlock(block, renderCitation, `b${blockIndex++}`)
      if (node) {
        nodes.push(node)
      }
    }
  }

  while ((match = fence.exec(source)) !== null) {
    pushText(source.slice(cursor, match.index))
    const codeStart = fence.lastIndex
    const close = source.indexOf('```', codeStart)
    const code = close < 0 ? source.slice(codeStart) : source.slice(codeStart, close)
    nodes.push(
      <pre key={`b${blockIndex++}`} data-language={match[1] || undefined}>
        <code>{code.replace(/\n$/, '')}</code>
      </pre>,
    )
    if (close < 0) {
      return nodes
    }
    cursor = close + 3
    fence.lastIndex = cursor
  }
  pushText(source.slice(cursor))
  return nodes
}
