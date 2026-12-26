import React from "react";

export default function AudioPlayer({ label, url, info }) {
  return (
    <div className="player">
      <div className="caption"><strong>{label}</strong><span>{info}</span></div>
      <audio aria-label={label} controls preload="metadata" src={url} />
    </div>
  );
}
