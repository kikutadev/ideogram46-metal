#!/usr/bin/env ruby
require "json"
root=File.expand_path("..",__dir__)
data=JSON.parse(File.read(File.join(root,"benchmarks/rust-bf16-full-and-residency.json")))
runs=data.fetch("full").fetch("runs")
values=runs.map{|r| [r.fetch("wall_s"),r.fetch("steps").sum{|s|s.fetch("gpu_s")} ]}
{"light"=>["#18243b","#52647c","#dce4ee","#9aa7be","#007d83"],"dark"=>["#e4eaf5","#acbad0","#364153","#687b98","#48c7c4"]}.each do |theme,(fg,muted,grid,base,fast)|
  svg=<<~SVG
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 250" width="760" height="250" role="img">
      <title>Original BF16 generation — M1 Max, 1024 × 1024, 12 steps, seed 42</title>
      <g font-family="Arial, Helvetica, sans-serif">
        <text x="20" y="26" font-size="16" font-weight="700" fill="#{fg}">Original BF16 · time in seconds (lower is better)</text>
  SVG
  [0,50,100,150,200].each do |v|
    x=210+v*2.35
    svg+=%Q(    <path d="M#{x} 48V211" stroke="#{grid}"/><text x="#{x}" y="232" text-anchor="middle" font-size="11" fill="#{muted}">#{v}</text>\n)
  end
  ["Generation wall","DiT GPU total"].each_with_index do |label,j|
    y=65+85*j
    svg+=%Q(    <text x="20" y="#{y+23}" font-size="13" font-weight="600" fill="#{fg}">#{label}</text>\n)
    values.each_with_index do |v,i|
      yy=y+i*30; w=v[j]*2.35; color=[base,fast][i]
      svg+=%Q(    <rect x="210" y="#{yy}" width="#{w.round(2)}" height="22" rx="3" fill="#{color}"/><text x="#{(220+w).round(2)}" y="#{yy+15}" font-size="12" fill="#{fg}">#{format("%.2f",v[j])}</text>\n)
      svg+=%Q(    <text x="195" y="#{yy+15}" text-anchor="end" font-size="11" fill="#{muted}">#{i==0 ? "Control" : "8 SIMDgroups"}</text>\n)
    end
  end
  svg+="  </g>\n</svg>\n"
  File.write(File.join(root,"assets/bf16-benchmark-#{theme}.svg"),svg)
end
