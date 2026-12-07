// Splits a URL into scheme / host / path so people can see what the models read.
export function splitUrl(url) {
  const m = url.match(/^([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)?([^/?#]*)(.*)$/);
  return { scheme: m?.[1] || "", host: m?.[2] || "", rest: m?.[3] || "" };
}

export default function UrlAnatomy({ url }) {
  const { scheme, host, rest } = splitUrl(url);
  return (
    <div className="anatomy" aria-label="URL broken into scheme, host and path">
      <code className="anatomy-url">
        {scheme && <span className="seg seg-scheme">{scheme}</span>}
        <span className="seg seg-host">{host}</span>
        {rest && <span className="seg seg-path">{rest}</span>}
      </code>
      <div className="anatomy-key">
        {scheme && <span className="key key-scheme">scheme</span>}
        <span className="key key-host">host</span>
        {rest ? <span className="key key-path">path and query</span> : <span className="key key-none">no path</span>}
      </div>
    </div>
  );
}
