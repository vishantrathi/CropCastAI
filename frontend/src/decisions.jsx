import React, { useState } from 'react';
import { ArrowRight, Activity, Database, Wheat } from 'lucide-react';
import { Badge, Card, Heading, Num, Select, Stat, Status, Table, marketOptions, money, number, useAction, useApi } from './ui';

export function Yield({ catalog, district, setDistrict }) {
  const [year, setYear] = useState(catalog.yield_years[1]);
  const [advanced, setAdvanced] = useState(false);
  const [area, setArea] = useState('');
  const [weather, setWeather] = useState({});
  const [state, run] = useAction();
  const [explanationState, explain] = useAction();
  const [explanationInput, setExplanationInput] = useState(null);
  const explanation = useApi('/models/explainability');
  const result = state.data;
  return <>
    <Heading title="Crop yield prediction" description="Estimate district-level yield for Rabi wheat in Haryana." />
    <div className="two-col">
      <Card title="Yield inputs" subtitle="Choose an archived year or enter a full-season scenario.">
        <form onSubmit={async (event) => {
          event.preventDefault();
          const inputs = { district, year: Number(year), ...(advanced ? {
            district_area_ha: Number(area),
            weather: Object.fromEntries(Object.entries(weather).map(([key, value]) => [key, Number(value)])),
          } : {}) };
          const prediction = await run('/yield', inputs);
          setExplanationInput(prediction ? inputs : null);
        }}>
          <div className="form-grid"><Select label="District" value={district} onChange={setDistrict} options={catalog.districts} />
            <Num label="Agricultural start year" value={year} onChange={setYear} min={1981} max={advanced ? 2100 : 2017} step={1} /></div>
          <label className="check"><input type="checkbox" checked={advanced} onChange={(event) => setAdvanced(event.target.checked)} /> Enter seasonal weather and district area</label>
          {advanced && <div className="form-grid"><Num label="District cultivated area (ha)" value={area} onChange={setArea} min={1} />
            {catalog.weather_features.map((key) => <Num key={key} label={key.replaceAll('_', ' ')} value={weather[key] ?? ''}
              onChange={(value) => setWeather({ ...weather, [key]: value })} />)}</div>}
          <button className="primary" disabled={state.loading}>Estimate yield <ArrowRight size={16} /></button>
        </form>
      </Card>
      <Card title="Yield estimate"><Status state={state} />
        {result ? <><Badge mode={result.source_mode} />
          <div className="big-result">{number.format(result.yield_t_ha)} <small>t/ha</small></div>
          <p>{result.district} · Wheat · Rabi {result.year}</p>
          {result.observed_t_ha != null && <p>Archived actual: {number.format(result.observed_t_ha)} t/ha</p>}
          <p className="notice">{result.note}</p>
          {result.out_of_range.length > 0 && <p className="notice">Outside historical ranges: {result.out_of_range.join(', ')}.</p>}
          <button type="button" className="secondary" disabled={!explanationInput || explanationState.loading}
            onClick={() => explain('/models/explainability/local', explanationInput)}>Explain this estimate</button>
        </> : !state.loading && !state.error && <p className="notice">Enter inputs to see the estimate.</p>}
      </Card>
    </div>
    <Card title="Prediction explanation" subtitle="Local Shapley contributions for the fitted residual forest; trend is shown separately.">
      <Status state={explanationState} />
      {explanationState.data && <>
        <p>Model baseline: {number.format(explanationState.data.baseline_yield_kg_ha)} kg/ha ·
          trend component: {number.format(explanationState.data.trend_component_kg_ha)} kg/ha ·
          additivity residual: {number.format(explanationState.data.reconciliation_error_kg_ha)} kg/ha.</p>
        <Table headers={['Feature', 'Local Shapley contribution (kg/ha)']}
          rows={explanationState.data.features.map((item) =>
            [item.feature.replaceAll('_', ' '), number.format(item.shap_value_kg_ha)])} />
        <p className="notice">{explanationState.data.method} · {explanationState.data.permutations} permutations ·
          {explanationState.data.background_rows} training-period background rows.</p>
      </>}
    </Card>
    <Card title="Global yield model explanation"
      subtitle="Mean absolute SHAP contribution in the model's residual stage; this is not specific to the selected prediction.">
      <Status state={explanation} />
      {explanation.data && <Table headers={['Feature', 'Mean |SHAP| (kg/ha)', 'RF impurity importance']}
        rows={explanation.data.features.map((item) =>
          [item.feature.replaceAll('_', ' '), number.format(item.mean_abs_shap_kg_ha), number.format(item.rf_impurity_importance)])} />}
    </Card>
  </>;
}

export const defaultBudget = { area_ha: 2, yield_t_ha: 4.5, price_inr_q: 2400, cost_inr_ha: 54000, logistics_inr: 1800, downside_pct: 15 };
const budgetFields = [
  ['area_ha', 'Farm area (ha)', .01], ['yield_t_ha', 'Yield (t/ha)', .01], ['price_inr_q', 'Expected price (₹/q)', .01],
  ['cost_inr_ha', 'Cultivation cost (₹/ha)', 0], ['logistics_inr', 'Transport and fees (₹)', 0],
  ['downside_pct', 'Yield and price decrease (%)', 0, 100],
];
const numericBudget = (fields) => Object.fromEntries(budgetFields.map(([key]) => [key, Number(fields[key])]));

function BudgetFields({ values, setValues }) {
  return <div className="form-grid">{budgetFields.map(([key, label, min, max]) =>
    <Num key={key} label={label} value={values[key]} min={min} max={max} onChange={(value) => setValues({ ...values, [key]: value })} />)}</div>;
}

export function Profit({ saveBudget }) {
  const [values, setValues] = useState(defaultBudget);
  const [state, run] = useAction();
  const result = state.data;
  return <>
    <Heading title="Profitability calculator" description="Estimate production, revenue and margin using your own figures." />
    <div className="two-col">
      <Card title="Farm economics" subtitle="Calculations use 10 quintals per tonne.">
        <form onSubmit={async (event) => { event.preventDefault(); const assumptions = numericBudget(values);
          if (await run('/profit', assumptions)) saveBudget(assumptions); }}>
          <BudgetFields {...{ values, setValues }} />
          <button className="primary" disabled={state.loading}>Calculate profit <ArrowRight size={16} /></button>
        </form>
      </Card>
      <Card title="Profit estimate"><Status state={state} />
        {result ? <><Badge mode={result.source_mode} /><div className="big-result">{money.format(result.profit_inr)}</div><p>{result.risk}</p>
          <dl className="result-details">{[
            ['Expected production', number.format(result.production_t) + ' t'], ['Revenue', money.format(result.revenue_inr)],
            ['Total costs', money.format(result.total_cost_inr)], ['Downside profit', money.format(result.downside_profit_inr)],
            ['Break-even price', money.format(result.break_even_inr_q) + '/q'],
          ].map(([term, amount]) => <div key={term}><dt>{term}</dt><dd>{amount}</dd></div>)}</dl>
        </> : !state.loading && !state.error && <p className="notice">Calculate a scenario to see the result.</p>}
      </Card>
    </div>
  </>;
}

export function Recommend() {
  const [candidates, setCandidates] = useState([
    { ...defaultBudget, id: 1, crop: 'Wheat', suitable: false },
    { ...defaultBudget, id: 2, crop: 'Mustard', suitable: false, yield_t_ha: 1.5, price_inr_q: 5600, cost_inr_ha: 35000 },
  ]);
  const [state, run] = useAction();
  function update(next) {
    setCandidates(candidates.map((item) => item.id === next.id ? next : item));
  }
  return <>
    <Heading title="Crop recommendation" description="Rank crop scenarios you have confirmed are suitable for your farm." />
    <Card title="Candidate crops" subtitle="Replace the example values with your own expected yields, selling prices and costs.">
      <form onSubmit={(event) => { event.preventDefault(); run('/recommendations', { candidates: candidates.map((item) =>
        ({ ...numericBudget(item), crop: item.crop, suitable: item.suitable })) }); }}>
        <div className="candidates">{candidates.map((item) => <fieldset key={item.id}>
          <div className="candidate-heading"><label className="field">Crop name<input required maxLength={80} value={item.crop}
            onChange={(event) => update({ ...item, crop: event.target.value })} /></label>
            {candidates.length > 1 && <button type="button" className="quiet" aria-label={'Remove ' + item.crop}
              onClick={() => setCandidates(candidates.filter((candidate) => candidate.id !== item.id))}>Remove</button>}</div>
          <label className="check"><input type="checkbox" checked={item.suitable}
            onChange={(event) => update({ ...item, suitable: event.target.checked })} /> Suitable for my soil, season and water access</label>
          <BudgetFields values={item} setValues={update} />
        </fieldset>)}</div>
        <div className="actions"><button className="primary" disabled={state.loading}>Rank crops <ArrowRight size={16} /></button>
          <button type="button" className="secondary" disabled={candidates.length >= 20}
            onClick={() => setCandidates([...candidates, { ...defaultBudget, id: Date.now(), crop: '', suitable: false }])}>Add crop</button></div>
      </form>
    </Card>
    <Status state={state} />
    {state.data && <Card title="Ranked crops" subtitle={state.data.basis} aside={<Badge mode="scenario" />}>
      <Table headers={['Crop', 'Expected profit', 'Downside profit', 'Risk']} rows={state.data.ranking.map((item) =>
        [item.crop, money.format(item.profit_inr), money.format(item.downside_profit_inr), item.risk])} />
      {state.data.excluded.length > 0 && <p className="notice">Excluded: {state.data.excluded.join(', ')}</p>}
    </Card>}
  </>;
}

export function Assistant({ catalog, district, setDistrict, marketId, setMarketId, budget }) {
  const [topic, setTopic] = useState('research');
  const [weatherMode, setWeatherMode] = useState('historical');
  const [year, setYear] = useState(catalog.yield_years[1]);
  const [question, setQuestion] = useState('');
  const [state, run] = useAction();
  const topics = [['research', 'Research and guidance'], ['crop', 'Crop yield'], ['market', 'Mandi prices'],
    ['weather', 'District weather'], ['profitability', 'Farm profitability']].map(([value, label]) => ({ value, label }));
  return <>
    <Heading title="Agricultural AI assistant" description="Ask for published evidence or request a result from a CropCast tool." />
    <Card title="Ask CropCast"><form onSubmit={(event) => {
      event.preventDefault(); run('/chat', { question, topic, district, year: Number(year), market_id: marketId ?? null,
        weather_mode: weatherMode, budget });
    }}>
      <div className="form-grid wide"><Select label="Topic" value={topic} onChange={setTopic} options={topics} />
        {['crop', 'weather'].includes(topic) && <Select label="District" value={district} onChange={setDistrict} options={catalog.districts} />}
        {topic === 'weather' && <Select label="Weather source" value={weatherMode} onChange={setWeatherMode}
          options={[{ value: 'historical', label: 'Historical observations' }, { value: 'live', label: 'Current weather forecast' }]} />}
        {(topic === 'crop' || (topic === 'weather' && weatherMode === 'historical')) &&
          <Num label="Historical year" value={year} onChange={setYear} min={1981} max={2017} step={1} />}
        {topic === 'market' && catalog.markets.length > 0 && <Select label="Mandi series" value={marketId} onChange={setMarketId}
          options={marketOptions(catalog.markets)} />}
      </div>
      {topic === 'research' && <div className="suggestions">{[
        'What does a Soil Health Card measure?', 'What are modal mandi prices?', 'Where can I find historical crop yield?',
      ].map((text) => <button type="button" className="secondary" key={text} onClick={() => setQuestion(text)}>{text}</button>)}</div>}
      <label className="field">Question<textarea required minLength={3} maxLength={1000} rows={3} value={question}
        placeholder="Ask about the selected topic" onChange={(event) => setQuestion(event.target.value)} /></label>
      {topic === 'profitability' && !budget && <p className="notice">Calculate a budget in Profitability to attach your assumptions.</p>}
      <button className="primary" disabled={state.loading}>Ask CropCast <ArrowRight size={16} /></button>
    </form></Card>
    <Status state={state} />
    {state.data && <Card title="Answer" aside={<Badge mode={state.data.source_mode} />}>
      <p className="answer">{state.data.answer}</p>
      {state.data.citations.length > 0 && <ol className="citations">{state.data.citations.map((item, index) =>
        <li key={index}><a href={item.url} target="_blank" rel="noreferrer">{item.title}{item.page ? ' · Page ' + item.page : ''}</a></li>)}</ol>}
    </Card>}
  </>;
}

export function Performance() {
  const state = useApi('/performance');
  const data = state.data;
  return <>
    <Heading title="Model performance" description="Inspect held-out yield results and independent price backtests." /><Status state={state} />
    {data && <>
      <div className="stats-grid">
        <Stat icon={Wheat} name="Yield test MAE" value={number.format(data.yield.test_metrics_2013_2017.test_mae) + ' kg/ha'} detail="2013–2017 observations" />
        <Stat icon={Activity} name="Yield test RMSE" value={number.format(data.yield.test_metrics_2013_2017.test_rmse) + ' kg/ha'} detail="2013–2017 observations" />
        <Stat icon={Activity} name="Yield test R²" value={number.format(data.yield.test_metrics_2013_2017.test_r2)} detail={data.yield.selected_model} />
        <Stat icon={Database} name="Matched yield panel" value={data.yield.dataset_rows_total + ' rows'} detail="ICRISAT and NASA POWER" />
      </div>
      <Card title="Yield model comparison" subtitle="Expanding-year CV and held-out errors in kg/ha." aside={<Badge mode="historical" />}>
        <Table headers={['Model', 'CV RMSE', 'Test MAE', 'Test RMSE']} rows={data.yield_comparison.map((item) =>
          [item.model_name, number.format(item.cv_rmse_mean), number.format(item.test_mae), number.format(item.test_rmse)])} />
      </Card>
      <Card title="Price forecast backtest" subtitle="Validation MAE selects the model for each horizon." aside={<Badge mode={data.price_mode} />}>
        <Table headers={['Horizon', 'Model', 'MAE (₹/q)', 'WAPE', 'Coverage', 'Labels']} rows={data.price.map((item) =>
          [item.horizon + ' days', item.model + (item.selected ? ' · Selected' : ''), number.format(item.mae),
            item.wape_pct + '%', item.coverage_pct + '%', item.n])} />
      </Card>
      {data.real_experiment && <Card title="Observed-price experiments" subtitle={'Exploratory AGMARKNET holdout · split ' + data.real_experiment.split}
        aside={<Badge mode="historical" />}>
        <Table headers={['Horizon', 'Model', 'Train labels', 'Test labels', 'MAE (₹/q)', 'RMSE (₹/q)']}
          rows={data.real_experiment.results.filter((item) => item.model).map((item) =>
            [item.horizon + ' days', item.model, item.train_n, item.test_n, item.mae, item.rmse])} />
        <p className="notice">Small, historical holdouts. These experiments do not establish current forecast reliability.</p>
      </Card>}
    </>}
  </>;
}
