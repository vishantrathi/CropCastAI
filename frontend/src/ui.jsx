import React, { useEffect, useState } from 'react';
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ChevronDown } from 'lucide-react';

export const money = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 });
export const number = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 });
export const modes = { historical: 'Historical', live: 'Live forecast', scenario: 'Scenario', unavailable: 'Unavailable', research: 'Research' };
export const dateLabel = (value) => new Date(value + 'T00:00:00Z').toLocaleDateString('en-IN', { day: 'numeric', month: 'short', timeZone: 'UTC' });
export const query = (path, args) => path + '?' + new URLSearchParams(args);

async function request(path, options) {
  const response = await fetch('/api/v1' + path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(Array.isArray(result.detail) ? result.detail.map((item) => item.msg).join(' · ') : result.detail || 'Request failed.');
  return result;
}

export function useApi(path) {
  const [state, save] = useState({});
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    request(path, { signal: controller.signal }).then((data) => save({ path, data }))
      .catch((error) => { if (!controller.signal.aborted) save({ path, error: error.message }); });
    return () => controller.abort();
  }, [path]);
  return !path ? {} : state.path === path ? state : { loading: true };
}

export function useAction() {
  const [state, save] = useState({});
  async function run(path, body) {
    save({ loading: true });
    try {
      const data = await request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      save({ data });
      return data;
    } catch (error) {
      save({ error: error.message });
    }
  }
  return [state, run];
}

export function Badge({ mode }) {
  return mode && <span className={'badge badge-' + mode}><i />{modes[mode] ?? mode}</span>;
}

export function Status({ state }) {
  if (state.error) return <p role="alert" className="notice error">{state.error}</p>;
  if (state.loading) return <p role="status" className="notice">Loading…</p>;
}

export function Heading({ title, description, children }) {
  return <header className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{children}</header>;
}

export function Card({ title, subtitle, children, aside }) {
  return <section className="card"><header className="card-header"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{aside}</header>{children}</section>;
}

export function Stat({ icon: Icon, name, value, detail }) {
  return <article className="stat"><span className="stat-icon"><Icon size={19} /></span><p>{name}</p><strong>{value}</strong><small>{detail}</small></article>;
}

export function Select({ label, value, onChange, options }) {
  return <label className="field">{label}<span className="select-wrap"><select value={value}
    onChange={(event) => onChange(event.target.value)}>{options.map((item) =>
      <option key={item.value ?? item} value={item.value ?? item}>{item.label ?? item}</option>)}</select><ChevronDown size={15} /></span></label>;
}

export function Num({ label, value, onChange, min, max, step = 'any' }) {
  return <label className="field">{label}<input type="number" required value={value} min={min} max={max} step={step}
    onChange={(event) => onChange(event.target.value)} /></label>;
}

export function Horizon({ value, onChange }) {
  return <div className="segmented" aria-label="Forecast horizon">{[7, 15, 30].map((days) =>
    <button type="button" key={days} aria-pressed={days === value} onClick={() => onChange(days)}>{days} days</button>)}</div>;
}

export function Table({ headers, rows }) {
  return rows.length ? <div className="table-wrap"><table><thead><tr>{headers.map((name) => <th scope="col" key={name}>{name}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{row.map((cell, column) => <td key={column}>{cell}</td>)}</tr>)}</tbody></table></div>
    : <p className="notice">No records available.</p>;
}

export function Chart({ data, unit = '₹/q', label = 'Observed price', id = 'prices', format = dateLabel }) {
  if (!data.length) return <p className="notice">No observations available.</p>;
  const isCalendar = typeof data[0].date === 'string';
  const axisData = data.map((item) => ({ ...item, time: isCalendar ? Date.parse(item.date) : item.date }));
  const formatTime = (time) => format(isCalendar ? new Date(time).toISOString().slice(0, 10) : time);
  const yearTicks = !isCalendar ? axisData.filter(({ time }) => time % 5 === 0).map(({ time }) => time) : undefined;
  return <div className="plot">
    <ResponsiveContainer width="100%" height="100%" minWidth={1} minHeight={1}>
      <ComposedChart data={axisData} margin={{ top: 12, right: 20, bottom: 3 }}>
        <defs><linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#4ba883" stopOpacity=".28" /><stop offset="100%" stopColor="#4ba883" stopOpacity=".01" />
        </linearGradient></defs>
        <CartesianGrid stroke="#e5ede8" vertical={false} strokeDasharray="4 4" />
        <XAxis dataKey="time" type="number" scale={isCalendar ? 'time' : 'linear'} domain={['dataMin', 'dataMax']}
          ticks={yearTicks} minTickGap={40} tickFormatter={formatTime} axisLine={false} tickLine={false}
          tick={{ fill: '#627269', fontSize: 11 }} />
        <YAxis width={52} domain={['auto', 'auto']} axisLine={false} tickLine={false} tick={{ fill: '#627269', fontSize: 11 }} />
        <Tooltip labelFormatter={formatTime} formatter={(value, name) => [number.format(value) + ' ' + unit, name]} />
        <Area type="monotone" dataKey="price" name={label} stroke="#25795c" strokeWidth={2.4} fill={'url(#' + id + ')'} />
        {data.some((row) => row.forecast != null) && <Line dataKey="forecast" name="Forecast" stroke="#ad722c" strokeWidth={2} strokeDasharray="5 4" />}
      </ComposedChart>
    </ResponsiveContainer>
  </div>;
}

export const marketOptions = (rows) => rows.map((row) => ({ value: row.id, label: row.name + ' · ' + row.variety }));
