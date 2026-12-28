import './ui/styles.css';
import { mount } from 'svelte';
import App from './ui/App.svelte';

const target = document.getElementById('app');
if (!target) {
  throw new Error('Missing #app mount element');
}

mount(App, { target });
