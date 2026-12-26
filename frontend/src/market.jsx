import React, { useState } from 'react';
import { ArrowRight, ArrowUpRight, Calculator, Database, MapPin, MessageSquareText, TrendingUp, Wheat } from 'lucide-react';
import { Badge, Card, Chart, Heading, Horizon, Num, Select, Stat, Status, Table, marketOptions, modes, money, number, query, useApi } from './ui';

function ForecastPanel({ catalog, marketId, setMarketId, horizon, setHorizon, series }) {
  const record = series.data;
  const history = record?.history.slice(-42) ?? [];
  const latest = history.at(-1);
  const data = latest ? [...history.slice(0, -1), { ...latest, forecast: latest.price },
    ...record.forecasts.filter((item) => item.horizon <= horizon).map((item) => ({ date: item.date, forecast: item.price }))] : [];
  return <Card title="Wheat price outlook" subtitle="Modal price per quintal" aside={<Horizon value={horizon} onChange={setHorizon} />}>
    <div className="chart-meta">
      {catalog.markets.length > 0 && <Select label="Mandi series" value={marketId} onChange={setMarketId} options={marketOptions(catalog.markets)} />}
      <div className="legend"><span>Observed</span><span>Forecast</span></div>
    </div>
    <Status state={series} />
    {record ? <><Chart data={data} /><footer className="source"><Badge mode={record.source_mode} /> {record.source} · Origin {record.as_of}</footer></>
      : !series.loading && !series.error && <p className="notice">No forecast snapshot is loaded.</p>}
  </Card>;
}

export function Overview(props) {
  const { catalog, series, horizon, archive } = props;
  const record = series.data;
  const point = record?.forecasts.find((row) => row.horizon === horizon);
  const previous = record?.history.at(-1)?.price;
  const delta = previous && point ? (point.price / previous - 1) * 100 : null;
  return <>
    <Heading title="Agricultural overview" description="Yield, market prices and farm economics for Haryana wheat."><Badge mode={catalog.market_mode} /></Heading>
    <section className="hero"><div>
      <div className="hero-context"><MapPin size={15} /> Haryana, India</div>
      <h2>Plan the season.<br />Compare your options.</h2>
      <p>Explore district yield, review mandi prices and test how your costs affect farm profit.</p>
      <a href="#yield" className="hero-button">Explore yield estimates <ArrowRight size={16} /></a>
    </div><Wheat className="hero-wheat" size={255} strokeWidth=".7" aria-hidden="true" /></section>
    <div className="stats-grid">
      <Stat icon={Wheat} name="Yield model coverage" value={catalog.districts.length + ' districts'} detail="Haryana wheat · Rabi" />
      <Stat icon={TrendingUp} name={horizon + '-day mandi estimate'} value={point ? money.format(point.price) + '/q' : '—'} detail={record?.name ?? 'Price snapshot unavailable'} />
      <Stat icon={ArrowUpRight} name="Change from last report" value={delta == null ? '—' : (delta > 0 ? '+' : '') + number.format(delta) + '%'}
        detail={record ? modes[record.source_mode] + ' forecast' : 'Forecast comparison'} />
      <Stat icon={Database} name="Historical mandi reports" value={archive.data ? number.format(archive.data.records) : '—'}
        detail={archive.data?.records ? 'CEDA / AGMARKNET' : 'Local archive'} />
    </div>
    <div className="overview-grid">
      <ForecastPanel {...props} />
      <Card title="Decision tools" subtitle="Explore options for your harvest">
        {[
          ['profit', Calculator, 'Estimate farm profit', 'Test yield, price and cost assumptions'],
          ['mandis', MapPin, 'Compare mandis', 'Review estimated proceeds after transport'],
          ['assistant', MessageSquareText, 'Ask about agriculture', 'Read answers with linked sources'],
        ].map(([id, Icon, title, detail]) => <a href={'#' + id} key={id} className="quick-link">
          <span className="stat-icon"><Icon size={18} /></span><span><strong>{title}</strong><small>{detail}</small></span>
          <ArrowRight className="quick-arrow" size={16} /></a>)}
      </Card>
    </div>
  </>;
}

export function Prices(props) {
  const record = props.series.data;
  return <>
    <Heading title="Mandi price forecast" description="Explore 7-, 15- and 30-day estimates by market and variety."><Badge mode={record?.source_mode} /></Heading>
    <ForecastPanel {...props} />
    {record && <Card title="Forecast by horizon" subtitle="Estimated modal prices and nominal 90% error bands.">
      <Table headers={['Horizon', 'Target date', 'Estimate / q', 'Error band / q', 'Model']}
        rows={record.forecasts.map((row) => [row.horizon + ' days', row.date, money.format(row.price),
          money.format(row.low) + ' – ' + money.format(row.high), row.model])} />
    </Card>}
    {record && <SellWindows key={record.id} record={record} />}
  </>;
}

function SellWindows({ record }) {
  const [offer, setOffer] = useState('');
  const [holding, setHolding] = useState(1);
  const [path, setPath] = useState(null);
  const result = useApi(path);
  return <Card title="Compare selling windows" subtitle="Test a same-day offer against the forecast horizons." aside={<Badge mode={record.source_mode} />}>
    <form onSubmit={(event) => {
      event.preventDefault();
      setPath(query('/market/sell-windows', { market_id: record.id, current_offer_inr_q: offer, holding_cost_inr_q_day: holding }));
    }}>
      <div className="form-grid">
        <Num label={'Same-day offer on ' + record.as_of + ' (₹/q)'} value={offer} onChange={setOffer} min={.01} max={10000000} />
        <Num label="Daily holding cost (₹/q)" value={holding} onChange={setHolding} min={0} max={100000} />
      </div>
      <button className="primary">Compare selling windows <ArrowRight size={16} /></button>
    </form>
    <Status state={result} />
    {result.data && <><p className="notice">{result.data.basis}</p>
      <Table headers={['Option', 'Target date', 'Net price / q', 'Downside net price / q']} rows={result.data.options.map((option) =>
        [option.horizon ? option.horizon + ' days' : 'Sell on origin date', option.date,
          money.format(option.net_price), money.format(option.downside_net_price)])} /></>}
  </Card>;
}

export function Mandis({ catalog, marketId, setMarketId, horizon, setHorizon }) {
  const selected = catalog.markets.find((item) => item.id === marketId);
  const [fields, update] = useState({ quantity_q: 20, distance_km: 15, transport_inr_per_km: 12, fee_inr_per_q: 0 });
  const [path, setPath] = useState(null);
  const result = useApi(path);
  return <>
    <Heading title="Nearby mandi comparison" description="Compare expected net proceeds within the same district, crop and variety." />
    <Card title="Trip assumptions" aside={<Horizon value={horizon} onChange={setHorizon} />}>
      {selected ? <form onSubmit={(event) => {
        event.preventDefault();
        setPath(query('/market/compare', { ...fields, horizon, district: selected.district, crop: selected.crop,
          variety: selected.variety, origin_market: selected.id }));
      }}><div className="form-grid wide">
        <Select label="Reference mandi" value={marketId} onChange={setMarketId} options={marketOptions(catalog.markets)} />
        {[
          ['quantity_q', 'Quantity (quintals)', .01, 100000], ['distance_km', 'One-way distance to alternatives (km)', 0, 500],
          ['transport_inr_per_km', 'Transport (₹/km)', 0, 10000], ['fee_inr_per_q', 'Fees (₹/q)', 0, 100000],
        ].map(([key, label, min, max]) => <Num key={key} label={label} value={fields[key]} min={min} max={max}
          onChange={(value) => update({ ...fields, [key]: value })} />)}
      </div><button className="primary">Compare mandis <ArrowRight size={16} /></button></form> : <p className="notice">No forecast series available.</p>}
    </Card>
    <Status state={result} />
    {result.data && <Card title="Estimated net proceeds" subtitle={result.data.basis} aside={<Badge mode={result.data.source_mode} />}>
      <Table headers={['Mandi', 'Target date', 'Price / q', 'Round trip', 'Net proceeds']}
        rows={result.data.markets.map((row) => [row.name, row.date, money.format(row.price), money.format(row.round_trip_inr), money.format(row.net_inr)])} />
    </Card>}
  </>;
}

export function History({ catalog, district, setDistrict, archive }) {
  const [selected, setSelected] = useState(null);
  const id = selected ?? archive.data?.markets[0]?.id;
  const yields = useApi(query('/yield/history', { district }));
  const prices = useApi(id ? query('/market/archive', { market_id: id }) : null);
  return <>
    <Heading title="Historical trends" description="Inspect archived crop yields and wholesale price observations."><Badge mode="historical" /></Heading>
    <Card title="District wheat yield" subtitle="ICRISAT observations in tonnes per hectare.">
      <Select label="District" value={district} onChange={setDistrict} options={catalog.districts} /><Status state={yields} />
      {yields.data && <Chart id="yield" unit="t/ha" label="Observed yield" format={String}
        data={yields.data.observations.map((row) => ({ date: row.year, price: row.yield_t_ha }))} />}
    </Card>
    <Card title="Archived mandi prices" subtitle="CEDA / AGMARKNET modal prices in ₹/quintal.">
      <Status state={archive} /><Status state={prices} />
      {id && <Select label="Market series" value={id} onChange={setSelected} options={marketOptions(archive.data.markets)} />}
      {prices.data && <Chart id="archive" data={prices.data.history} />}
      {archive.data?.source_mode === 'unavailable' && <p className="notice">No local historical price archive is loaded.</p>}
    </Card>
  </>;
}
