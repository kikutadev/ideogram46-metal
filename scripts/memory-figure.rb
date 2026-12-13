#!/usr/bin/env ruby
require "json"
root=File.expand_path("..",__dir__)
load_json=->(f){JSON.parse(File.read(File.join(root,"benchmarks",f)))}
bf=load_json.call("rust-bf16-release-regression.json")
q8=load_json.call("rust-native-1024-12-cutover.json")
base=load_json.call("mflux-q8-baseline.json")
gib=->(bytes){bytes.to_f / (1024**3)}
native=gib.call(q8.fetch("peak_physical_bytes"))
mflux=gib.call(base.fetch("mflux").fetch("peak_physical_bytes"))
peak=gib.call(bf.fetch("peak_footprint_bytes"))
reduction=((1-native/mflux)*100).round
raise "inconsistent benchmark geometry" unless %w[width height steps seed].all?{|k|bf[k]==q8[k] && q8[k]==base[k]}
{"light"=>["#18243b","#53647b","#dce4ee","#e9f5f4","#007d83","#8292ab"],"dark"=>["#e7effa","#a9b9ce","#344356","#102e33","#50d5ca","#72839e"]}.each do |theme,(fg,muted,grid,tint,accent,bar)|
  svg=<<~SVG
  <svg xmlns="http://www.w3.org/2000/svg" width="760" height="385" viewBox="0 0 760 385" role="img">
    <title>Low-memory image generation on M1 Max. Official BF16: #{format("%.2f",peak)} GiB peak physical footprint. Separate historical Q8 comparison: #{format("%.2f",mflux)} GiB mflux and #{format("%.2f",native)} GiB native Rust.</title>
    <rect width="760" height="385" rx="12" fill="#{theme=="dark" ? "#0d1117" : "#ffffff"}"/>\n    <g font-family="Arial, Helvetica, sans-serif">
      <rect x="12" y="8" width="736" height="148" rx="12" fill="#{tint}"/>
      <text x="36" y="38" font-size="15" font-weight="700" fill="#{accent}" letter-spacing="1.2">ORIGINAL BF16 · RELEASE REGRESSION</text>
      <text x="36" y="111" font-size="68" font-weight="700" fill="#{fg}" letter-spacing="-3">#{format("%.2f",peak)}<tspan font-size="32" letter-spacing="-1"> GiB</tspan></text>
      <path d="M347 51V131" stroke="#{grid}"/>
      <text x="372" y="75" font-size="20" font-weight="700" fill="#{fg}">Peak process footprint</text>
      <text x="372" y="101" font-size="16" fill="#{muted}">Original weights · no added quantization</text>
      <text x="372" y="125" font-size="15" fill="#{muted}">1024 × 1024 · 12 steps · M1 Max</text>
      <text x="24" y="190" font-size="19" font-weight="700" fill="#{fg}">#{reduction}% lower peak footprint</text>
      <text x="24" y="215" font-size="15" fill="#{muted}">Historical Q8 · same checkpoint, prompt, seed and resolution</text>
  SVG
  x0=190.0; scale=22.0
  [0,5,10,15,20].each do |n|
    x=x0+n*scale
    svg+=%Q(    <path d="M#{x} 230V332" stroke="#{grid}"/><text x="#{x}" y="351" text-anchor="middle" font-size="12" fill="#{muted}">#{n}</text>\n)
  end
  [["mflux / MLX",mflux,bar],["Ideogram46 Metal",native,accent]].each_with_index do |(label,v,color),i|
    y=243+i*48
    width=v*scale
    svg+=%Q(    <text x="176" y="#{y+21}" text-anchor="end" font-size="16" font-weight="#{i==1 ? 700 : 400}" fill="#{fg}">#{label}</text>\n)
    svg+=%Q(    <rect x="#{x0}" y="#{y}" width="#{width.round(2)}" height="30" rx="4" fill="#{color}"/><text x="#{(x0+width+10).round(2)}" y="#{y+21}" font-size="16" font-weight="700" fill="#{fg}">#{format("%.2f",v)}</text>\n)
  end
  svg+=%Q(    <text x="710" y="351" text-anchor="end" font-size="12" fill="#{muted}">GiB</text>\n)
  svg+=%Q(    <text x="24" y="376" font-size="12" fill="#{muted}">macOS peak process physical footprint · historical single runs · not total system RAM</text>\n)
  svg+="  </g>\n</svg>\n"
  File.write(File.join(root,"assets","memory-#{theme}.svg"),svg)
end
