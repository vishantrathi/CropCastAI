import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity, BarChart3, Calculator, CircleHelp, Clock3, LayoutDashboard, Leaf, MapPin, Menu,
  MessageSquareText, Sprout, TrendingUp, Wheat,
} from 'lucide-react';
import { dateLabel, query, Status, useApi } from './ui';
import { History, Mandis, Overview, Prices } from './market';
import { Assistant, Performance, Profit, Recommend, Yield } from './decisions';
import './styles.css';

const menu = [
  ['overview', 'Overview', LayoutDashboard, Overview],
  ['yield', 'Yield Prediction', Wheat, Yield],
  ['prices', 'Mandi Forecast', TrendingUp, Prices],
  ['recommend', 'Crop Recommendation', Sprout, Recommend],
  ['profit', 'Profitability', Calculator, Profit],
  ['mandis', 'Mandi Comparison', MapPin, Mandis],
  ['assistant', 'AI Assistant', MessageSquareText, Assistant],
  ['history', 'Historical Trends', BarChart3, History],
  ['performance', 'Model Performance', Activity, Performance],
];
const getPage = () => menu.find(([id]) => id === location.hash.slice(1)) ?? menu[0];

function App() {
  const [[pageId, title, , Page], setPage] = useState(getPage);
  const [sidebar, setSidebar] = useState(false);
  const [chosenDistrict, setDistrict] = useState(null);
  const [chosenMarket, setMarketId] = useState(null);
  const [horizon, setHorizon] = useState(15);
  const [budget, saveBudget] = useState(null);
  useEffect(() => {
    const sync = () => { setPage(getPage()); setSidebar(false); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);
  const status = useApi('/catalog');
  const catalog = status.data;
  const district = chosenDistrict ?? (catalog?.districts.includes('Karnal') ? 'Karnal' : catalog?.districts[0]);
  const marketId = chosenMarket ?? catalog?.markets.find((market) => market.district === 'Karnal')?.id ?? catalog?.markets[0]?.id;
  const series = useApi(marketId ? query('/market', { market_id: marketId }) : null);
  const archive = useApi('/market/archive');
  return <div className="app-shell">
    <a className="skip" href="#main-content" onClick={(event) => { event.preventDefault(); document.querySelector('main').focus(); }}>Skip to content</a>
    <aside className={'sidebar ' + (sidebar ? 'open' : '')}>
      <a className="brand" href="#overview"><span><Sprout size={24} /></span><strong>CropCast <em>AI</em></strong></a>
      <nav aria-label="Main navigation">{menu.map(([id, label, Icon]) => <a href={'#' + id} key={id}
        aria-current={pageId === id ? 'page' : undefined} onClick={() => setSidebar(false)}><Icon size={18} />{label}</a>)}</nav>
      <a href="#assistant" className="sidebar-help"><CircleHelp size={17} /> Ask CropCast</a>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <button className="menu-button" aria-label="Toggle navigation" aria-expanded={sidebar} onClick={() => setSidebar(!sidebar)}><Menu size={23} /></button>
        <span className="topbar-title">{title}</span>
        <div className="topbar-meta"><span><MapPin size={15} /> Haryana</span>
          {catalog?.market_as_of && <span><Clock3 size={15} /> Snapshot {dateLabel(catalog.market_as_of)} {catalog.market_as_of.slice(0, 4)}</span>}</div>
      </header>
      <main id="main-content" tabIndex={-1}><Status state={status} />
        {catalog && <Page {...{ catalog, district, setDistrict, marketId, setMarketId, horizon, setHorizon, series, archive, budget, saveBudget }} />}
      </main>
      <footer className="footer"><Leaf size={14} /> CropCast AI <span>Haryana wheat pilot</span></footer>
    </div>
  </div>;
}

createRoot(document.getElementById('root')).render(<App />);
